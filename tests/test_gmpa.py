import os
from pathlib import Path
import random
import subprocess
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils.gmpa import G3, GaussianMixture, Mixture


BASE = "48fe48415e295825b7b8f5de6ff4f4a42ae2385b"
ROOT = Path(__file__).resolve().parents[1]
# Preserve empty Git variables across earlier Windows patch.dict(os.environ) tests.
GIT_ENV = os.environ.copy()


def load_g3(source):
    module = {}
    exec(compile(source, "utils/gmpa.py", "exec"), module)
    return module["G3"]


def rng_state():
    state = np.random.get_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return (random.getstate(), state[0], state[1].tobytes(), state[2:],
            torch.get_rng_state().numpy().tobytes(), [s.numpy().tobytes() for s in cuda])


class G3Tests(unittest.TestCase):
    def test_original_path_bitwise_equivalence(self):
        source = subprocess.check_output(["git", "show", BASE + ":utils/gmpa.py"],
                                         cwd=ROOT, env=GIT_ENV)
        baseline, current = load_g3(source)(1993), G3(1993)
        rng = np.random.default_rng(14)
        x = np.repeat(np.eye(3), [152, 223, 125], axis=0)
        x += .01 * rng.normal(size=x.shape)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        state = rng_state()
        with self.assertLogs(level="INFO") as logs:
            baseline.fit(7, 83, x)
            current.fit(7, 83, x)
        fits = [line for line in logs.output if "converged=" in line]
        self.assertEqual(len(fits), 2)
        self.assertEqual(fits[1], fits[0] + " attempt=0 init_seed=3598173672")
        for a, b in zip(baseline.mixtures[83], current.mixtures[83]):
            self.assertEqual(a.tobytes(), b.tobytes())
        for task in (8, 9, 10):
            self.assertEqual(baseline.sample(task, 83, 500).tobytes(),
                             current.sample(task, 83, 500).tobytes())
        self.assertEqual(state, rng_state())

    def test_retry_reproducible_and_isolated(self):
        x = np.repeat(np.eye(3), 4, axis=0)
        original = GaussianMixture.predict_proba
        state = rng_state()
        reference = G3(1993)
        reference.fit(7, 84, x)
        results = []
        for _ in range(2):
            model = G3(1993)
            seeds = []

            def responsibilities(candidate, data):
                self.assertNotIn(83, model.mixtures)
                np.testing.assert_array_equal(data, x)
                seeds.append(candidate.random_state)
                if len(seeds) == 1:
                    return np.repeat(np.eye(3), [1, 5, 6], axis=0)
                return original(candidate, data)

            with patch.object(GaussianMixture, "predict_proba", responsibilities):
                with self.assertLogs(level="INFO") as logs:
                    model.fit(7, 83, x)
            self.assertEqual(seeds, [3598173672, 1899321958])
            self.assertIn("accepted_attempt=1", logs.output[-1])
            model.fit(7, 84, x)
            for a, b in zip(reference.mixtures[84], model.mixtures[84]):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(reference.sample(8, 84, 500), model.sample(8, 84, 500))
            results.append([a.tobytes() for a in model.mixtures[83]] +
                           [model.sample(8, 83, 500).tobytes()])
        self.assertEqual(results[0], results[1])
        self.assertEqual(state, rng_state())

    def test_support_thresholds_and_first_valid(self):
        x = np.repeat(np.eye(3), 2, axis=0)
        hard_only = np.array([[1,0,0], [.4,.6,0], [.4,.6,0], [.4,.6,0], [0,0,1], [0,0,1]])
        ess_only = np.eye(3).repeat(2, axis=0)
        ess_only[1] = [.6,.4,0]
        valid = np.eye(3).repeat(2, axis=0)
        with patch.object(GaussianMixture, "predict_proba",
                          side_effect=[hard_only, ess_only, valid]) as predict:
            model = G3(1993)
            model.fit(7, 83, x)
        self.assertEqual(predict.call_count, 3)
        self.assertIn(83, model.mixtures)

    def test_numeric_errors_never_retry(self):
        x = np.eye(3).repeat(3, axis=0)
        for error in (ValueError, np.linalg.LinAlgError):
            def corrupt(candidate, data):
                candidate.fit_predict(data)
                if error is ValueError:
                    candidate.weights_[0] = np.nan
                else:
                    candidate.covariances_[0, 0, 0] = -1
            model = G3(1993)
            with patch.object(GaussianMixture, "fit", autospec=True, side_effect=corrupt) as fit:
                with self.assertRaises(error):
                    model.fit(0, 0, x)
                self.assertEqual(fit.call_count, 1)
                self.assertFalse(model.mixtures)

    def test_k1_in_memory_substitution(self):
        source = (ROOT / "utils/gmpa.py").read_text(encoding="utf8")
        for anchor in ("n_components=3", "minlength=3", "K=3"):
            self.assertEqual(source.count(anchor), 1)
            source = source.replace(anchor, anchor[:-1] + "1")
        x = np.random.default_rng(12).normal(size=(500, 8))
        with self.assertLogs(level="INFO") as logs:
            model = load_g3(source)(1993)
            model.fit(7, 83, x)
        record = next(r for r in logs.records if "ESS=" in r.msg)
        self.assertEqual(record.args[5].shape, (1,))
        np.testing.assert_array_equal(record.args[7], [500.])
        self.assertEqual(model.mixtures[83].covariances.shape, (1, 8, 8))
        samples = model.sample(8, 83, 500)
        self.assertEqual(samples.shape, x.shape)
        self.assertTrue(np.isfinite(samples).all())

    def test_weighted_full_covariance_without_normalization(self):
        model = G3(1993)
        weights = np.array([.1, .3, .6])
        means = np.array([[-10., 0.], [0., 0.], [10., 0.]])
        cov = np.array([[1., .75], [.75, 1.]])
        model.mixtures[0] = Mixture(weights, means, np.stack([cov] * 3))
        rows = model.sample(1, 0, 20000)
        self.assertEqual(rows.dtype, np.float32)
        labels = np.digitize(rows[:, 0], [-5., 5.])
        np.testing.assert_allclose(np.bincount(labels) / len(rows), weights, atol=.015)
        np.testing.assert_allclose(np.cov((rows - means[labels]).T), cov, atol=.04)
        self.assertFalse(np.array_equal(rows, model.sample(2, 0, 20000)))
        np.testing.assert_array_equal(rows, model.sample(1, 0, 20000))

    def test_high_dimensional_fit(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(3, 1, 512)) + .1 * rng.normal(size=(3, 16, 512))
        x = x.reshape(-1, 512)
        model = G3(1993)
        model.fit(0, 0, x / np.linalg.norm(x, axis=1, keepdims=True))
        self.assertEqual(model.mixtures[0].covariances.shape, (3, 512, 512))
        self.assertTrue(np.isfinite(model.sample(1, 0, 500)).all())

    def test_invalid_fits_do_not_replace_replay(self):
        x = np.repeat([[1., 0.], [0., 1.], [-1., 0.]], [8, 8, 1], axis=0)
        model = G3(1993)
        with self.assertLogs(level="INFO") as logs:
            with self.assertRaisesRegex(ValueError, "degenerate component after 6 attempts"):
                model.fit(7, 83, x)
        seeds = [r.args[-1] for r in logs.records if "converged=" in r.msg]
        self.assertEqual(seeds, [3598173672, 1899321958, 424466926,
                                 1107093222, 3221562753, 1189809100])
        self.assertFalse(model.mixtures)
        with patch.object(GaussianMixture, "fit", autospec=True,
                          side_effect=self.unconverged_fit) as fit:
            with self.assertRaisesRegex(RuntimeError, "converge"):
                model.fit(0, 0, x)
            self.assertEqual(fit.call_count, 1)
        self.assertFalse(model.mixtures)

    @staticmethod
    def unconverged_fit(model, x):
        model.fit_predict(x)
        model.converged_ = False
