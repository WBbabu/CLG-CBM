import unittest
from unittest.mock import patch

import numpy as np

from utils.gmpa import G3, GaussianMixture, Mixture


class G3Tests(unittest.TestCase):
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
        with self.assertRaisesRegex(ValueError, "degenerate"):
            model.fit(0, 0, x)
        with patch.object(GaussianMixture, "fit", autospec=True,
                          side_effect=self.unconverged_fit):
            with self.assertRaisesRegex(RuntimeError, "converge"):
                model.fit(0, 0, x)
        self.assertFalse(model.mixtures)

    @staticmethod
    def unconverged_fit(model, x):
        model.fit_predict(x)
        model.converged_ = False
