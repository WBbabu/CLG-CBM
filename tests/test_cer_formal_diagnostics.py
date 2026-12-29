"""All data here are synthetic. Check the observations against independent arithmetic."""
from copy import deepcopy
import json
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from models import cer_proxy_torch_train as core
from utils import cer_formal_diagnostics as diag


def inputs(device):
    rng = np.random.default_rng(39)
    def matrix(n, m):
        return torch.as_tensor(rng.normal(size=(n, m)), device=device)
    U = F.normalize(matrix(40, 13))
    W = matrix(4, 40)/50
    W[:, 20:] = 0.
    x = F.normalize(matrix(61, 13))
    y = 2 + torch.arange(len(x), device=device) % 2
    means = F.normalize(matrix(2, 13))*.4
    return U, W, x, y, means


class FormalDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def check_gradients(self, device):
        U, W, x, y, means = inputs(device)
        go, gn, uo, un = diag._ce_gradients(U, W, x, y, means)
        u, w = U.clone().requires_grad_(), W.clone().requires_grad_()
        for rows, dg, du in (([means[0:1], means[1:]], go, uo), ([x[y==2], x[y==3]], gn, un)):
            begin = 0 if dg is go else 2
            ce = 0.
            for i, part in enumerate(rows, begin):
                z = F.linear(F.linear(part, u), w)
                ce = ce - z.log_softmax(-1)[:, i].mean()/4
            gw, gu = torch.autograd.grad(ce, [w, u])
            torch.testing.assert_close(gw, dg, atol=1e-13, rtol=1e-11)
            torch.testing.assert_close(gu, du, atol=1e-13, rtol=1e-11)
        initial = diag.gradient_report(U, W, x, y, means)
        ref = core.diagnostics(U, W, U, 20, x, y, means)
        self.assertAlmostEqual(initial["w_grad"], ref["w_grad"], places=12)
        self.assertAlmostEqual(initial["cbl"]["ce_fro"], ref["ce_u_grad"], places=12)
        self.assertAlmostEqual(initial["old"]["history"]["fro"], float(go[:2, 20:].norm()))
        self.assertEqual(initial["old"]["smooth"]["zero_columns"], 20)
        self.assertEqual(diag.rank_report(U)["rank"], 13)
        json.dumps(initial, allow_nan=False)

    def test_gradient_sources_match_separate_autograd_and_joint_reference(self):
        self.check_gradients("cpu")

    def test_common_row_shift_and_conditional_contrast(self):
        g = torch.tensor([[4., 1., -2.], [4., -1., 2.]], dtype=torch.double) * core.L1
        a = diag._head_signal(g, torch.ones(3, dtype=torch.bool))
        self.assertEqual(a["zero_contrast_above"], 1)
        self.assertAlmostEqual(a["contrast_over_2l1"]["max"], 2.)
        self.assertAlmostEqual(a["common_fro"]**2+a["centered_fro"]**2, a["fro"]**2, places=14)
        b = diag._head_signal(g+2., torch.tensor([True, True, False]))
        self.assertAlmostEqual(a["centered_fro"], b["centered_fro"], places=13)
        self.assertAlmostEqual(diag._sources(g, -g)["cancellation"], 1.)
        self.assertIsNone(diag._sources(g*0, g)["cosine"])
        c = diag._head_signal(g[:, :1], torch.tensor([True]))
        self.assertEqual(c["above_l1"], 2)
        self.assertEqual(c["zero_contrast_above"], 0)

    def check_lifecycle(self, device):
        U, W, x, y, means = inputs(device)
        tracker = diag.Tracker(U, W, 2)
        holder = W.clone()
        tracker.begin(U, W)
        ratio = []
        for j, scale in enumerate((1.5, 0., -1.25, 0.)):
            # A restart at each boundary makes each first bias-corrected step explicit.
            opt = core._Adam(W[None])
            grad = torch.zeros_like(W)
            grad[0, 21] = scale*core.L1
            after = opt.step(W[None], grad[None], .001, sparse=True)[0]
            # Even a zero gradient shrinks the inherited nonzero columns.
            ref = core._Adam(holder[None])
            holder = ref.step(holder[None], grad[None], .001, sparse=True)[0]
            moment = opt.m.clone()
            ratio.extend((moment[0, :2, 20:]/(1-.9)).abs()[W[:2, 20:]==0].cpu().tolist())
            tracker.step(W, after, opt)
            self.assertTrue(torch.equal(moment, opt.m))
            self.assertTrue(torch.equal(after, holder))
            W = after
            if j == 1:
                result = tracker.epoch(U, W, U, x, y, means, detail=True)
                saved = tracker.arrays()
                copied = deepcopy(tracker)
                tracker.begin(U, W)
        final = tracker.epoch(U, W, U, x, y, means, detail=False)
        json.dumps([result, final], allow_nan=False)
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["links"]["old"]["threshold_mismatch"], 0)
        self.assertEqual(result["links"]["old"]["final_active"], 0)
        self.assertAlmostEqual(result["links"]["old"]["epoch_abs_m_over_l1"]["max"],
                               max(ratio[:79])/core.L1)
        self.assertEqual(final["steps"], 4)
        data = tracker.arrays()
        np.testing.assert_array_equal(data["events"], [[1,0,21,1], [2,0,21,-1], [3,0,21,1], [4,0,21,-1]])
        self.assertEqual(saved["closed"][0,1], 1)
        self.assertEqual(copied.arrays()["closed"][0,1], 1)
        for name, value in dict(first_active_step=1, last_closed_step=4, active_steps=2,
                                last_active_step=3, opened=2, closed=2, zero_steps=2,
                                threshold_mismatch=0, momentum_above=2).items():
            self.assertEqual(data[name][0, 1], value)
        self.assertGreater(data["last_preclose_weight"][0,1], 0.)
        self.assertTrue(torch.equal(W, holder))
        self.assertEqual(final["links"]["old"]["retention"], 0.)
        self.assertIsNone(final["links"]["new"]["retention"])

    def test_lifecycle_events_capture_transient_reopen_and_snapshot_isolation(self):
        self.check_lifecycle("cpu")

    def test_zero_state_momentum_not_instantaneous_gradient(self):
        U, W, x, y, means = inputs("cpu")
        t = diag.Tracker(U, W, 2)
        opt = core._Adam(W[None])
        t.begin(U, W)
        # At step two, |g|=1.5*L1 but |mhat|=1.5*L1/1.9. Third step opens.
        for scale in (0., 1.5, 1.5):
            g = torch.zeros_like(W)
            g[2, 23] = scale * core.L1
            after = opt.step(W[None], g[None], .001, sparse=True)[0]
            t.step(W, after, opt)
            W = after
        r = t.epoch(U, W, U, x, y, means, detail=True)
        self.assertEqual(r["links"]["new"]["momentum_above"], 1)
        self.assertEqual(t.arrays()["first_active_step"][2, 3], 3)
        self.assertEqual(r["links"]["new"]["retention"], 1.)
        self.assertEqual(t.arrays()["events"].tolist(), [[3, 2, 23, 1]])

        # Force a bias-corrected equality at FP64 precision, then separately
        # check that a simulated rounding disagreement is counted, not hidden.
        t.begin(U, W)
        opt.n = 1000
        opt.m.zero_()
        opt.m[0, 0, 20] = core.L1
        t.step(W, W, opt)
        self.assertEqual(int(t.data["momentum_above"][0,0]), 0)
        self.assertEqual(int(t.data["threshold_mismatch"][0,0]), 0)
        changed = W.clone()
        changed[0,20] = -1.e-20
        t.step(W, changed, opt)
        self.assertEqual(int(t.data["threshold_mismatch"][0,0]), 1)

    def test_rank_and_decision_normal_degeneracy(self):
        A = torch.tensor([[1., 0.], [0., 0.], [0., 0.]], dtype=torch.double)
        B = torch.tensor([[0., 1.], [0., 0.], [0., 0.]], dtype=torch.double)
        self.assertIsNone(diag.rank_report(A)["condition"])
        self.assertTrue(diag.rank_report(torch.eye(3, dtype=torch.double))["spans"])
        report = diag._boundaries(A, B, 1)
        self.assertEqual(report["oo"]["pairs"], 0)
        self.assertIsNone(report["nn"]["mean_deg"])
        self.assertEqual(report["nn"]["degenerate"], 1)
        self.assertAlmostEqual(report["no"]["mean_deg"], 90.)
        self.assertAlmostEqual(report["no"]["mean_delta"], np.sqrt(2))
        self.assertAlmostEqual(diag._boundaries(A, A+1, 1)["all"]["mean_deg"], 0.)
        self.assertAlmostEqual(diag._boundaries(A, -A, 1)["all"]["mean_deg"], 180.)

    def test_t0_diagnostics_without_historical_population(self):
        U, W, x, y, means = inputs("cpu")
        W = W[:2]
        tracker = diag.Tracker(U, W, 0)
        tracker.begin(U, W)
        tracker.step(W, W, core._Adam(W[None]))
        r = tracker.epoch(U, W, U, x, y-2, means[:0], detail=True)
        self.assertIsNone(r["links"])
        self.assertEqual(tracker.arrays(), {})
        self.assertNotIn("old", r["gradients"])
        self.assertIsNone(r["response"]["inherited_std"])
        self.assertEqual(r["movement"]["axis_deg_from_start"], 0.)
        json.dumps(r, allow_nan=False)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_gradients_events_and_svd(self):
        self.check_gradients("cuda:0")
        self.check_lifecycle("cuda:0")
