"""P5 parity with sklearn 1.5.2 and the original stream-1 sampling contract."""
import unittest
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from utils import cer_proxy_gmpa as reference
from utils import cer_proxy_torch_gmpa as g3
from utils.cer_proxy_stream import make_source


def unit_data(n, d, seed=0):
    x = np.random.default_rng(seed).standard_normal((n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class P5TensorTests(unittest.TestCase):
    def setUp(self):
        limit = threadpool_limits(limits=1)
        self.addCleanup(limit.restore_original_limits)

    def compare(self, x, y, t, device="cpu", chunk=8):
        expected = reference.fit_birth(x, y, t, 1993)
        with patch("sklearn.mixture.GaussianMixture", side_effect=AssertionError("host fit")):
            view = g3.fit_birth(torch.as_tensor(x, device=device), torch.as_tensor(y, device=device),
                                t, 1993, chunk)
        self.assertEqual(set(view), reference.VIEW_KEYS)
        for key, v in view.items():
            self.assertEqual(str(v.device), device)
            if v.is_floating_point():
                self.assertEqual(v.dtype, torch.float64)
                np.testing.assert_allclose(v.cpu().numpy(), expected[key], atol=1e-9, rtol=1e-9)
            else:
                self.assertEqual(v.dtype, torch.long)
                np.testing.assert_array_equal(v.cpu().numpy(), expected[key])
        return view, expected

    def test_soft_assignments_independent_convergence_and_unequal_counts(self):
        x = unit_data(241, 5)
        y = (np.arange(241, dtype=np.int64) % 3) + 4
        view, expected = self.compare(x, y, 2)
        self.assertGreater(len(np.unique(expected["iterations"])), 1)
        self.assertTrue(np.any(expected["ess"] != expected["hard"]))
        single = g3.fit_birth(torch.tensor(x), torch.tensor(y), 2, 1993, chunk=1)
        for k in view:
            torch.testing.assert_close(single[k], view[k], atol=1e-9, rtol=1e-9)

    def test_actual_retries_do_not_replace_valid_classes(self):
        x = unit_data(24, 6)
        y = np.repeat(np.arange(10, 13, dtype=np.int64), 8)
        with self.assertLogs(level="WARNING"):
            view, _ = self.compare(x, y, 1)
        self.assertEqual(view["attempt"].tolist(), [1, 0, 1])

    def test_empty_component_exhaustion_and_no_retry_on_solver_error(self):
        x = torch.zeros(12, 4, dtype=torch.float64)
        x[:, 1] = 1
        y = torch.zeros(len(x), dtype=torch.long)
        with self.assertLogs(level="WARNING") as logged, self.assertRaisesRegex(ValueError, "6 attempts"):
            g3.fit_birth(x, y, 0, 1993)
        self.assertEqual(len(logged.records), 6)
        with patch.object(g3, "_fit_batch", side_effect=RuntimeError("did not converge")) as fit:
            with self.assertRaisesRegex(RuntimeError, "converge"):
                g3.fit_birth(x, y, 0, 1993)
        self.assertEqual(fit.call_count, 1)

    def test_fixed_draw_and_guarded_archive(self):
        _, x, y, _, _ = make_source("synthetic").arrive(1)
        view, expected = self.compare(x, y, 1)
        g3.validate_view(view)
        a, labels = g3.sample_fixed(view, 2, 1993, 400)
        b, original_labels = reference.sample_fixed(expected, 2, 1993, 400)
        np.testing.assert_array_equal(labels.numpy(), original_labels)
        np.testing.assert_allclose(a.numpy(), b, atol=1e-9, rtol=1e-9)
        self.assertTrue(torch.equal(a, g3.sample_fixed(view, 2, 1993, 400)[0]))
        self.assertFalse(torch.equal(a, g3.sample_fixed(view, 3, 1993, 400)[0]))
        for field in ("hard", "ess", "iterations", "weights", "attempt", "fit_seed", "labels"):
            invalid = view[field].clone()
            invalid.flatten()[0] = -1
            with self.assertRaises(ValueError):
                g3.validate_view(dict(view, **{field: invalid}))
        with self.assertRaises(ValueError):
            g3.validate_view(dict(view, features=torch.tensor(x)))
        bad = view["covariances"].clone()
        bad[0, 0, 0, 0] = -1.
        with self.assertRaisesRegex(ValueError, "positive definite"):
            g3.sample_fixed(dict(view, covariances=bad), 2, 1993, 400)
        for count in (0, .2):
            with self.assertRaises(ValueError):
                g3.sample_fixed(view, 2, 1993, count)

    def high_dimensional(self, device):
        # Real per-class dimensions, artificial samples from scratch.
        x = unit_data(800, 512, seed=10)
        y = (np.arange(800, dtype=np.int64) % 2) + 17
        view, expected = self.compare(x, y, 3, device)
        a, labels = g3.sample_fixed(view, 4, 1993, 400)
        b, true_labels = reference.sample_fixed(expected, 4, 1993, 400)
        self.assertEqual(str(a.device), device)
        self.assertEqual(str(labels.device), device)
        np.testing.assert_array_equal(labels.cpu().numpy(), true_labels)
        # FP32 pseudo-row roundtrip can move isolated features by an ulp.
        # Check the resulting FP64 risk and derivative with a near-tie pair.
        generator = np.random.default_rng(414)
        heads = np.repeat(generator.normal(size=(1, 20, 512))*.2, 2, axis=0)
        heads[1, 17] += 1e-3*b[true_labels == 17].mean(0)
        expected_loss, expected_grad = [], []
        for head in heads:
            logits = b @ head.T
            logits -= logits.max(1, keepdims=True)
            prob = np.exp(logits)
            prob /= prob.sum(1, keepdims=True)
            expected_loss.append(-np.log(prob[np.arange(len(b)), true_labels]).mean())
            prob[np.arange(len(b)), true_labels] -= 1.
            expected_grad.append(prob.T @ b / len(b))
        w = torch.tensor(heads, device=device, requires_grad=True)
        logits = a[None] @ w.transpose(1, 2)
        rows = torch.arange(len(a), device=device)
        loss = -logits.log_softmax(-1)[:, rows, labels].mean(1)
        grad, = torch.autograd.grad(loss.sum(), w)
        gap = expected_loss[0] - expected_loss[1]
        self.assertTrue(1e-7 < gap < 1e-5)
        self.assertGreater(float(loss[0]), float(loss[1]))
        np.testing.assert_allclose(loss.detach().cpu().numpy(), expected_loss, atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(grad.cpu().numpy(), expected_grad, atol=1e-9, rtol=1e-9)

    def test_rank_deficient_full_covariance_512(self):
        self.high_dimensional("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
    def test_cuda_g3_cholesky_and_paired_sample(self):
        self.high_dimensional("cuda:0")
        self.compare(unit_data(241, 5), (np.arange(241, dtype=np.int64) % 3)+4, 2, "cuda:0")
