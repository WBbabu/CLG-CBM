import unittest

import numpy as np
from scipy.special import softmax

from utils.cer_proxy_archive import archive_birth, expand_anchor, validate_view
from utils.cer_proxy_reference import audit_point, audit_prepared, prepare_audit, scalar_ce
from utils.cer_proxy_risk import risk_and_grad


class RiskTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(71)
        self.x = self.rng.normal(size=(100, 6))
        self.x /= np.linalg.norm(self.x, axis=1, keepdims=True)
        self.y = np.repeat([2, 3], [33, 67])
        self.A = self.rng.normal(size=(4, 7))
        self.A[:, -1] = 0
        self.v = archive_birth(self.x, self.y, self.A)
        self.a0 = expand_anchor(self.v["REF"]["Astar"], 9)
        self.audit = prepare_audit(self.x, self.y, self.v["REF"], 9)

    def score(self, a, name):
        return risk_and_grad(a, name, self.v[name])

    def test_mass_group_label_cancellation(self):
        groups = self.v["P2"]
        self.assertEqual(len(groups["masses"]), 4)
        for i, label in enumerate(groups["labels"]):
            mask = groups["owners"] == label
            pi = groups["masses"][mask]
            self.assertAlmostEqual(pi.sum(), .5)
            np.testing.assert_allclose(pi @ groups["centres"][mask], self.v["P1"]["means"][i]/2)
        f, mu = self.audit.actual.features, self.audit.grouped.features
        p, pg = softmax(f @ self.a0.T, axis=1), softmax(mu @ self.a0.T, axis=1)
        independent = (p.T * self.audit.actual.weights) @ f - (pg.T * groups["masses"]) @ mu
        np.testing.assert_allclose(independent, self.audit.slope, atol=1e-14)
        # KL is centre-to-observation, not observation-to-centre.
        confidence = softmax(self.x @ self.A[:, :-1].T, axis=1)[np.arange(len(self.y)), self.y]
        kl = 0.
        for j, owner in enumerate(groups["owners"]):
            mask = self.y == owner
            prob = confidence if j % 2 == 0 else 1 - confidence
            sample_kl = (np.log(pg[j]) - np.log(p[mask])) @ pg[j]
            kl += (prob[mask] * self.audit.actual.weights[mask]) @ sample_kl
        self.assertAlmostEqual(kl, self.audit.delta, places=13)

    def test_merged_groups_and_empty_group(self):
        # A single observed class has p_y=1. Zero-mass groups are absent.
        x = self.x[:30]
        a = archive_birth(x, np.zeros(30, dtype=int), self.A[:1])
        np.testing.assert_array_equal(a["P2"]["masses"], [1.])
        # One tiny group (nine observations) is merged independently of class 3.
        b = archive_birth(self.x, np.repeat([2, 3], [9, 91]), self.A)
        np.testing.assert_array_equal(b["P2"]["owners"], [2, 3, 3])
        np.testing.assert_allclose(b["P2"]["centres"][0], self.x[:9].mean(0))
        np.testing.assert_allclose(b["P2"]["masses"].sum(), 1.)

    def test_constant_support_and_singleton_moment(self):
        x = np.tile([1., 0.], (20, 1))
        v = archive_birth(x, np.ones(20, dtype=int), np.zeros((2, 3)))
        np.testing.assert_allclose(v["P4"]["V"], 0., atol=1e-14)
        a = np.zeros((3, 3))
        np.testing.assert_allclose(risk_and_grad(a, "P4", v["P4"])[1],
                                   scalar_ce(a, x, np.ones(20, dtype=int))[1], atol=1e-14)

    def test_views_are_independent_and_fail_closed(self):
        p1 = self.score(self.a0, "P1")[0]
        p2 = self.score(self.a0, "P2")[0]
        d = self.score(self.a0, "D")[0]
        with self.assertRaises(ValueError):
            risk_and_grad(self.a0, "P2", self.v["P4"])
        with self.assertRaises(ValueError):
            validate_view("D", dict(self.v["D"], beta=self.v["P4"]["beta"]))
        with self.assertRaises(ValueError):
            risk_and_grad(self.a0, "REF", self.v["REF"])
        self.v["P4"]["correction"] *= -3
        self.v["P4"]["centres"] *= 0
        self.v["REF"]["Astar"] *= 8
        for name, expected in [("P1", p1), ("P2", p2), ("D", d)]:
            self.assertEqual(self.score(self.a0, name)[0], expected)

    def test_true_gradient_and_bounds_arbitrary_points(self):
        for scale in (0, .05, .5, 2, 10, 100):
            a = self.a0 + self.rng.normal(size=self.a0.shape) * scale
            risk, grad, audit = audit_prepared(a, self.audit)
            exact, gradient = scalar_ce(a, self.x, self.y)
            self.assertAlmostEqual(risk, exact, places=11)
            np.testing.assert_allclose(grad, gradient, atol=1e-13)
            p3, g3, _ = self.score(a, "P3")
            p4, g4, info = self.score(a, "P4")
            self.assertLessEqual(audit["violation"], 1e-12)
            self.assertAlmostEqual(info["l"], audit["l"], places=10)
            self.assertAlmostEqual(info["h"], audit["h"], places=9)
            self.assertAlmostEqual(audit["p4"], p4, places=11)
            self.assertLessEqual(abs(p4-risk), abs(p3-risk) + 1e-12)
            self.assertLessEqual(abs(p4-risk), min(audit["h"], audit["q"]) + 1e-12)
            g2 = self.score(a, "P2")[1]
            diff = np.linalg.norm(grad-g2)**2 - np.linalg.norm(grad-g3)**2
            self.assertAlmostEqual(diff, audit["slope_advantage"], places=12)
            if scale == 0:
                self.assertAlmostEqual(p3, risk, places=13)
                np.testing.assert_allclose(g4, grad, atol=1e-14)

    def test_finite_differences_all_arms_and_clip_branches(self):
        high = self.a0 * .1
        high[:, -1] = 1.e3 * self.audit.slope[:, -1]
        low = self.a0 * .1
        direction = self.rng.normal(size=self.a0.shape)
        for a, branch in [(low, "lower"), (self.a0, "interior"), (high, "upper")]:
            self.assertEqual(self.score(a, "P4")[2]["branch"], branch)
            for name in ("P1", "P2", "P3", "P4", "Q", "D"):
                _, grad, _ = self.score(a, name)
                step = direction * 1e-6
                slope = (self.score(a+step, name)[0] - self.score(a-step, name)[0]) / 2e-6
                self.assertAlmostEqual(slope, np.sum(grad * direction), delta=2e-8)

    def test_kink_one_sided_directional_derivatives(self):
        # Artificial intercept sets a precise lower kink independently of roundoff.
        v = self.v["P4"]
        v["correction"][:] = 0.
        v["correction"][0, 0] = 1.
        v["correction"][1, 0] = -1.
        a = self.a0.copy()
        a[:2, 0] = 0.
        v["beta"] = np.asarray(0.)
        _, _, info = self.score(a, "P4")
        self.assertEqual(info["branch"], "boundary")
        self.assertGreater(info["h"], 0.)
        for s in (-1., 1.):
            b = a.copy()
            b[0, 0] += s*1.e-6
            extra = self.score(b, "P4")[0] - self.score(b, "P2")[0]
            self.assertAlmostEqual(extra / 1.e-6, max(s, 0.), places=8)

    def test_slope_removed_delta_kept_and_endpoint_switch(self):
        keep = self.a0
        swap = .1 * keep
        at, bt = (self.score(a, "D") for a in (keep, swap))
        self.assertEqual(at[2]["branch"], "interior")
        self.assertEqual(bt[2]["branch"], "upper")
        self.assertAlmostEqual(at[2]["delta"], self.audit.delta)
        self.assertNotAlmostEqual(at[2]["delta"], float(self.v["P4"]["beta"]))
        self.assertNotAlmostEqual(at[0]-bt[0], self.score(keep, "P2")[0]-self.score(swap, "P2")[0])
        for a in (keep, swap):
            d = self.score(a, "D")[2]
            self.assertAlmostEqual(self.score(a, "D")[0], d["j"] + min(d["delta"], d["h"]))

    def test_unbounded_affine_counterexample(self):
        x = np.tile([[-1.], [1.]], (15, 1))
        y = np.full(len(x), 2)
        v = archive_birth(x, y, np.array([[1., 0.], [-1., 0.], [0., 0.]]))
        a = np.array([[-100., 0.], [100., 0.], [0., 0.], [0., 0.]])
        risk = audit_point(a, x, y, v["REF"])[0]
        self.assertGreater(risk, 99)
        self.assertLess(risk_and_grad(a, "P3", v["P3"])[0], -40.)
        self.assertAlmostEqual(risk_and_grad(a, "P4", v["P4"])[0], np.log(4))

    def test_per_cohort_clip_is_not_clipping_pooled(self):
        a = self.a0 * .1
        v = self.v["P4"]
        other = dict(v, beta=np.asarray(v["beta"]+1))
        i = risk_and_grad(a, "P4", v)
        j = risk_and_grad(a, "P4", other)
        self.assertEqual((i[2]["branch"], j[2]["branch"]), ("lower", "upper"))
        pooled = risk_and_grad(a, "P4", dict(v, beta=np.asarray(v["beta"]+.5)))
        self.assertNotAlmostEqual((i[0]+j[0])/2, pooled[0])
