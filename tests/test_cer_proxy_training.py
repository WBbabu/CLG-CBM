"""Synthetic checks for the stage-one sparse semantic model."""
import json
import unittest

import numpy as np

from models import cer_joint_train as train
from utils.cer_statistics import unit_rows


def input_case(size=75):
    rng = np.random.default_rng(71)
    U, T = unit_rows(rng.normal(size=(14, 8))), unit_rows(rng.normal(size=(14, 8)))
    W = rng.normal(size=(5, 14)) * .01
    x, y = unit_rows(rng.normal(size=(size, 8))), 2 + np.arange(size) % 3
    old = unit_rows(rng.normal(size=(2, 8))) * np.array([[.2], [.45]])
    return U, W, T, 8, x, y, old


def direct_objective(U, W, T, x, y, old):
    """Independent scalar CE and one fixed batch of cubic semantic alignment."""
    loss = 0.
    for i in range(len(W)):
        rows = old[i:i + 1] if i < len(old) else x[y == i]
        for f in rows:
            scores = W @ (U @ f)
            loss += (np.logaddexp.reduce(scores) - scores[i]) / (len(W) * len(rows))
    for u, t in zip(U, T):
        z, target = (x @ u) ** 3, (x @ t) ** 3
        loss -= z @ target / (len(U) * np.linalg.norm(z) * np.linalg.norm(target))
    return loss + .5 * train.L2 * (W ** 2).sum()


class ObjectiveTests(unittest.TestCase):
    def test_scalar_value_and_independent_directional_derivatives(self):
        U, W, T, n, x, y, old = input_case(28)  # unequal class populations
        args = U, W, T, n, x, y, old
        out = train.diagnostics(*args)
        self.assertAlmostEqual(out["objective"], direct_objective(U, W, T, x, y, old)
                               + train.L1 * np.abs(W).sum(), places=12)
        mass = train._inputs(*args)[-1]
        _, _, _, gw, gu, gs, _ = train._batch(U, W, T, x, y, old, mass)
        rng, eps = np.random.default_rng(42), 1.e-6
        for du, dw in ((rng.normal(size=U.shape), np.zeros_like(W)),
                       (np.zeros_like(U), rng.normal(size=W.shape))):
            plus = direct_objective(U + eps * du, W + eps * dw, T, x, y, old)
            minus = direct_objective(U - eps * du, W - eps * dw, T, x, y, old)
            self.assertAlmostEqual((plus - minus) / (2 * eps),
                                   (gw * dw).sum() + ((gu + gs) * du).sum(), places=7)

    def test_tail_weighted_full_ce_and_stationarity(self):
        U, W, T, n, x, y, old = input_case(79)
        W.fill(0.)
        out = train.diagnostics(U, W, U, n, x, y, old)
        self.assertAlmostEqual(out["current_ce"], np.log(5))
        self.assertAlmostEqual(out["old_ce"], np.log(5))
        self.assertAlmostEqual(out["semantic"], -1.)
        means = np.vstack((old, [x[y == label].mean(axis=0) for label in range(2, 5)]))
        g = (means.mean(axis=0) - means) @ U.T / 5
        np.testing.assert_allclose(out["zero_head_row_max"], np.abs(g).max(axis=1))
        self.assertAlmostEqual(out["prox_w"], np.linalg.norm(np.maximum(abs(g) - train.L1, 0.)))
        self.assertEqual(out["inactive_violations"], int(np.sum(abs(g) > train.L1)))
        self.assertEqual(out["empty_rows"], 5)
        self.assertEqual(out["empty_cols"], len(U))
        self.assertEqual(out["no"], len(x))
        self.assertGreater(out["batch_threshold_disagreement"], 0.)
        self.assertEqual(out, json.loads(json.dumps(out, allow_nan=False)))

    def test_cubic_undefined_column_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "zero cubic response"):
            train._alignment(np.zeros((10, 2)), np.ones((10, 2)))
        with self.assertRaisesRegex(ValueError, "zero cubic response"):
            train._alignment(np.ones((10, 2)), np.zeros((10, 2)))

    def test_reject_old_examples_missing_new_rows_and_nonunit_inputs(self):
        U, W, T, n, x, y, old = input_case()
        for bad in (y - 1, y + 1, np.full(len(y), 2), y.astype(float)):
            with self.assertRaises(ValueError):
                train.diagnostics(U, W, T, n, x, bad, old)
        for bad in (x * 2, np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                train.diagnostics(U, W, T, n, bad, y, old)
        with self.assertRaises(ValueError):
            train.fit_block(U, W, T, n, x, y, old, 2, 9, checkpoints=(3,))

    def test_full_gradient_matches_unbiased_batch_average_but_not_thresholds(self):
        U, W, T, n, x, y, old = input_case(130)
        mass = train._inputs(U, W, T, n, x, y, old)[-1]
        full = train._batch(U, W, T, x, y, old, mass)
        acc = np.zeros_like(W)
        for ids in np.array_split(np.random.default_rng(77).permutation(len(y)), 4):
            result = train._batch(U, W, T, x[ids], y[ids], old, mass[ids])
            acc += len(ids) / len(y) * result[3]
        np.testing.assert_allclose(acc, full[3], atol=1e-13)
        out = train.diagnostics(U, W, T, n, x, y, old)
        self.assertGreater(out["batch_threshold_disagreement"], 0.)
        self.assertAlmostEqual(out["w_grad"], np.linalg.norm(acc))


class TrainingTests(unittest.TestCase):
    def test_warmup_shared_prefix_no_alias_and_historical_updates(self):
        args = input_case()
        original = [a.copy() if isinstance(a, np.ndarray) else a for a in args]
        run = train.fit_block(*args, 20, 77, checkpoints=(0, 1, 5, 10))
        short = train.fit_block(*args, 5, 77)
        for before, after in zip(original, args):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(run[1][0], args[0])
        self.assertEqual(run[1][2]["cbl_steps"], 0)
        self.assertEqual(run[5][2]["head_steps"], 10)
        self.assertEqual(run[5][2]["cbl_steps"], 8)
        for key in (0, 1):
            self.assertFalse(np.shares_memory(run[0][key], run[5][key]))
            np.testing.assert_array_equal(run[5][key], short[5][key])
        self.assertEqual(run[5][2], short[5][2])
        self.assertFalse(np.array_equal(run[5][0][:8], args[0][:8]))
        self.assertFalse(np.array_equal(run[5][0][8:], args[0][8:]))
        np.testing.assert_allclose(np.linalg.norm(run[5][0], axis=1), 1.)
        self.assertFalse(np.array_equal(run[20][1], run[5][1]))

    def test_t0_no_old_means_and_every_row_can_learn(self):
        U, W, T, _, x, y, _ = input_case(55)
        run = train.fit_block(U, np.zeros_like(W[2:]), T, 0, x, y - 2,
                              np.empty((0, x.shape[1])), 5, 2, checkpoints=(0, 1))
        self.assertIsNone(run[0][2]["old_axes"])
        self.assertIsNone(run[0][2]["old_ce"])
        self.assertEqual(run[0][2]["no"], 0)
        self.assertEqual(run[1][2]["empty_rows"], 0)
        self.assertEqual(run[1][2]["opened"], run[1][2]["active"])
        self.assertGreater(run[5][2]["max_confidence"], 1 / 3)

    def test_elementwise_proximal_adam_including_nonzero_state(self):
        w = np.array([0., 0., .2, -.6])
        opt = train._Adam(w)
        m, v = np.zeros_like(w), np.zeros_like(w)
        for i, g in enumerate((np.array([.0001, -.003, .9, -.2]),
                               np.array([.01, .001, .8, .5])), start=1):
            m = .9 * m + .1 * g
            v = .999 * v + .001 * g ** 2
            a = .001 / (np.sqrt(v / (1 - .999 ** i)) + 1e-8)
            z = w - a * (m / (1 - .9 ** i))
            expected = np.clip(z - train.L1 * a, 0., None) + np.clip(z + train.L1 * a, None, 0.)
            w = opt.step(w, g, .001, sparse=True)
            np.testing.assert_allclose(w, expected)
            if i == 1:
                self.assertEqual(w[0], 0.)
                self.assertGreater(w[1], 0.)

    def test_fixed_schedules_and_independent_long_branch(self):
        args = input_case(13)
        short = train.fit_block(*args, 60, 32, fixed=True, checkpoints=(1, 30, 31, 40, 41, 50, 51))
        long = train.fit_block(*args, 90, 32, fixed=True, checkpoints=(30, 31, 45, 46, 60, 61, 75, 76))
        for run, steps in ((short, (30, 40, 50)), (long, (45, 60, 75))):
            for i, end in enumerate(steps):
                self.assertAlmostEqual(run[end][2]["lr"], .001 * .1 ** i)
                self.assertAlmostEqual(run[end + 1][2]["lr"], .001 * .1 ** (i + 1))
        self.assertEqual(short[1][2]["cbl_steps"], 1)
        np.testing.assert_array_equal(short[30][1], long[30][1])
        self.assertFalse(np.array_equal(short[31][1], long[31][1]))

    def test_cross_class_threshold_counterexample(self):
        audit = train.l1_scale_audit()
        self.assertEqual([row["classes"] for row in audit], [25, 50, 75, 100])
        self.assertEqual([row["opened"] for row in audit], [250, 500, 0, 0])
        for row in audit:
            k = row["classes"]
            self.assertAlmostEqual(row["max_abs_grad"], .06 * (1 - 1 / k) / k)
            self.assertEqual(row["zero_head_stationary"], k >= 75)
            self.assertAlmostEqual(row["response_threshold"], k * train.L1)


if __name__ == "__main__":
    unittest.main()
