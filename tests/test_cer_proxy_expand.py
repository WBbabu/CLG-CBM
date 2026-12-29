import io
import unittest

import numpy as np
from scipy.special import softmax

from utils.cer_proxy_archive import (archive_birth, expand_anchor, expand_correction,
                                     validate_view)
from utils.cer_proxy_reference import prepare_audit, scalar_ce
from utils.cer_proxy_risk import risk_and_grad


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(139)
        self.x = self.rng.normal(size=(144, 7))
        self.x /= np.linalg.norm(self.x, axis=1, keepdims=True)
        self.y = np.repeat([3, 4, 5], 48)
        self.A = self.rng.normal(size=(6, 8))
        self.views = archive_birth(self.x, self.y, self.A)
        self.star = self.views["REF"]["Astar"]

    def test_expansion_conserves_probabilities_and_derivatives(self):
        for m in (1, 5, 10, 25, 50):
            k = len(self.A) + m
            a0 = expand_anchor(self.star, k)
            target = prepare_audit(self.x, self.y, self.views["REF"], k)
            for rows in (target.actual.features, target.grouped.features):
                before = softmax(rows @ self.star.T, axis=1)
                after = softmax(rows @ a0.T, axis=1)
                np.testing.assert_allclose(before[:, :-1], after[:, :-m], atol=1e-14)
                np.testing.assert_allclose(before[:, -1], after[:, -m:].sum(1), atol=1e-14)
                self.assertLessEqual(before[:, -1].max(), 1 / len(self.star))
            slope, beta = expand_correction(self.views["P3"], k)
            self.assertAlmostEqual(beta + np.sum(slope*a0), target.delta, places=13)
            np.testing.assert_allclose(slope, target.slope, atol=1e-14)
            np.testing.assert_allclose(slope.sum(0), 0, atol=1e-14)
            np.testing.assert_allclose(slope[-m:], np.tile(slope[-1], (m, 1)), atol=1e-14)
            for name in ("P3", "P4"):
                value, g, _ = risk_and_grad(a0, name, self.views[name])
                self.assertAlmostEqual(value, target.value, places=13)
                np.testing.assert_allclose(g, target.gradient, atol=1e-14)
        # A nonzero bias on the virtual gradient makes the log(m) sign identifiable.
        self.assertGreater(abs(slope[-1, -1]), 1e-8)

    def test_zero_sum_is_blind_also_off_anchor(self):
        k = 11
        slope, _ = expand_correction(self.views["P3"], k)
        drift = np.zeros_like(slope)
        drift[-1] = self.rng.normal(size=slope.shape[1])
        drift[-2] = -drift[-1]
        self.assertAlmostEqual(np.sum(slope*drift), 0.)
        a = self.rng.normal(size=slope.shape)
        changes = {}
        for name in ("P2", "P3"):
            values = [risk_and_grad(model, name, self.views[name])[0] for model in (a, a+drift)]
            changes[name] = values[1] - values[0]
        self.assertAlmostEqual(changes["P2"], changes["P3"], places=13)
        drift[-2] *= -1.
        self.assertGreater(abs(np.sum(slope*drift)), 1e-8)

    def test_true_second_response_to_zero_sum(self):
        m = 5
        a0 = expand_anchor(self.star, len(self.A)+m)
        b = np.zeros_like(a0)
        b[-1] = self.rng.normal(size=b.shape[1])
        b[-2] = -b[-1]
        features = np.column_stack((self.x, np.ones(len(self.x))))
        pstar = softmax(features @ self.star.T, axis=1)[:, -1]
        second = np.mean(pstar * np.sum((features @ b.T)**2, axis=1)) / m
        self.assertGreater(second, 0.)
        h = 1.e-3
        losses = [scalar_ce(a0 + step*b, self.x, self.y)[0] for step in (-h, 0., h)]
        self.assertAlmostEqual((losses[2]-losses[0]) / (2*h), 0., places=11)
        self.assertAlmostEqual((losses[0]+losses[2]-2*losses[1])/h**2, second, delta=1e-7)

    def test_label_permutation_and_softmax_gauge(self):
        k = 11
        perm = np.array([0, 2, 1, 5, 3, 4])
        v = archive_birth(self.x, np.argsort(perm)[self.y], self.A[perm])
        a = self.rng.normal(size=(k, self.A.shape[1]))
        order = np.r_[perm, [10, 8, 9, 6, 7]]
        other = a[order] + self.rng.normal(size=a.shape[1])
        for name in ("P1", "P2", "P3", "P4", "Q", "D"):
            before, g, _ = risk_and_grad(a, name, self.views[name])
            after, g2, _ = risk_and_grad(other, name, v[name])
            self.assertAlmostEqual(before, after)
            np.testing.assert_allclose(g[order], g2, atol=1e-14)

    def test_no_future_row_and_wrong_birth_rejected(self):
        with self.assertRaises(ValueError):
            expand_anchor(self.star, len(self.A))
        with self.assertRaises(ValueError):
            expand_correction(self.views["P4"], len(self.A))
        with self.assertRaises(ValueError):
            risk_and_grad(self.A, "P2", self.views["P2"])
        with self.assertRaises(ValueError):
            archive_birth(self.x, self.y-1, self.A)
        with self.assertRaises(ValueError):
            archive_birth(self.x*2, self.y, self.A)
        with self.assertRaises(ValueError):
            prepare_audit(self.x, self.y, self.views["REF"], len(self.A))

    def test_compressed_memory_and_roundtrip(self):
        for k, d in ((25, 16), (95, 512)):
            x = self.rng.normal(size=(64, d))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            a = self.rng.normal(size=(k, d+1))
            v = archive_birth(x, np.repeat([k-2, k-1], 32), a)
            size = {key: sum(t.nbytes for t in fields.values()) for key, fields in v.items()}
            self.assertEqual(size["P3"] - size["P2"], 8 * (k*(d+1)+1))
            self.assertEqual(size["P4"] - size["P3"], 8 * d*d)
            self.assertTrue(all("Astar" not in arm for name, arm in v.items() if name != "REF"))
            stream = io.BytesIO()
            np.savez(stream, **v["P4"])
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as saved:
                restored = dict(saved)
            validate_view("P4", restored)
            a0 = expand_anchor(v["REF"]["Astar"], k+5)
            direct = scalar_ce(a0, x, np.repeat([k-2, k-1], 32))[0]
            self.assertAlmostEqual(risk_and_grad(a0, "P4", restored)[0], direct, places=12)
