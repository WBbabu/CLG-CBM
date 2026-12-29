"""Device-side estimators and locked P6 against the independent CPU references."""
import json
import unittest

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from tests import test_cer_proxy_truth as fixtures
from utils import cer_proxy_archive as archive
from utils import cer_proxy_io as io
from utils import cer_proxy_reference as reference
from utils import cer_proxy_risk as cpu
from utils import cer_proxy_torch_risk as risk
from utils import cer_proxy_torch_truth as truth
from utils import cer_proxy_truth as old_truth


def cohort(device, counts=(33, 67)):
    rng = np.random.default_rng(71)
    x = rng.normal(size=(sum(counts), 6))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.repeat([2, 3], counts).astype(np.int64)
    A = rng.normal(size=(4, 7))
    A[:, -1] = 0
    data = tuple(torch.from_numpy(a).to(device) for a in (x, y, A))
    return data, risk.archive_birth(*data), archive.archive_birth(x, y, A)


class TorchRiskTests(unittest.TestCase):
    def setUp(self):
        limit = threadpool_limits(limits=1)
        self.addCleanup(limit.restore_original_limits)

    def compare(self, actual, expected, field=""):
        if isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected), field)
            for k, v in expected.items():
                self.compare(actual[k], v, k)
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(actual, expected):
                self.compare(a, b, field)
        elif expected is None or isinstance(expected, str):
            self.assertEqual(actual, expected, field)
        else:
            if torch.is_tensor(actual):
                actual = actual.detach().cpu().numpy()
            # arccos near 1 amplifies a one-ulp change in the cosine.
            np.testing.assert_allclose(actual, expected, rtol=2e-12,
                                       atol=3e-6 if field == "degrees" else 2e-12, err_msg=field)

    def _archive_and_bounds(self, device):
        (x, y, _), views, expected = cohort(device)
        self.compare(views, expected)
        for fields in views.values():
            for k, v in fields.items():
                self.assertEqual(v.device, torch.device(device))
                self.assertEqual(v.dtype, torch.long if k in ("owners", "labels") else torch.float64)
        for K in (5, 9, 54):
            anchor = risk.expand_anchor(views["REF"]["Astar"], K)
            self.compare(anchor, archive.expand_anchor(expected["REF"]["Astar"], K))
            corr, beta = risk.expand_correction(views["P3"], K)
            c, b = archive.expand_correction(expected["P3"], K)
            self.compare(corr, c)
            self.compare(beta, b)
            rows = torch.stack((anchor, .5*anchor, -3*anchor))
            p = truth.prepare_audit(x, y, views["REF"], K)
            values, grads, info = truth.audit_prepared(rows, p)
            self.assertEqual(values.device, x.device)
            self.assertEqual(grads.device, x.device)
            p4, gp4, _ = risk.batch_risk(rows, "P4", views["P4"])
            self.compare(gp4[0], grads[0].cpu().numpy())
            self.compare(p4, info["p4"].cpu().numpy())
            for i, row in enumerate(rows):
                ce, g = reference.scalar_ce(row.cpu().numpy(), x.cpu().numpy(), y.cpu().numpy())
                self.compare(values[i], ce)
                self.compare(grads[i], g)

    def test_archive_slope_expansion_and_double_bound(self):
        self._archive_and_bounds("cpu")

    def test_zero_support_merging_and_isolation(self):
        (x, y, A), views, ref = cohort("cpu", (9, 91))
        self.compare(views, ref)
        self.assertEqual(views["P2"]["owners"].tolist(), [2, 3, 3])
        single = risk.archive_birth(x, torch.zeros_like(y), A[:1])
        self.assertEqual(single["P2"]["masses"].tolist(), [1.])
        views["P4"]["centres"].zero_()
        self.compare(views["P2"], ref["P2"])
        for name in ("P1", "P2", "P3", "D", "Q", "REF"):
            with self.assertRaises(ValueError):
                risk.batch_risk(A[None], name, views["P4"])
        with self.assertRaises(ValueError):
            risk.validate_view("P2", dict(views["P2"], masses=views["P2"]["masses"].float()))
        with self.assertRaises(ValueError):
            risk.validate_view("D", dict(views["D"], beta=views["P4"]["beta"]))

    def _gradients(self, device):
        _, views, expected = cohort(device)
        anchor = risk.expand_anchor(views["REF"]["Astar"], 9)
        high = .1*anchor
        high[:, -1] = 1e3*risk.expand_correction(views["P4"], 9)[0][:, -1]
        A = torch.stack((.1*anchor, anchor, high)).requires_grad_()
        for name in ("P1", "P2", "P3", "P4", "D", "Q"):
            values, grads, details = risk.batch_risk(A, name, views[name])
            self.assertEqual(values.device, A.device)
            self.assertEqual(grads.device, A.device)
            auto = torch.autograd.grad(values.sum(), A)[0]
            torch.testing.assert_close(auto, grads, atol=1e-12, rtol=1e-12)
            if name == "P4":
                self.assertEqual(details["branch"].dtype, torch.long)
                self.assertEqual(details["branch"].tolist(), [0, 3, 1])
            for i, row in enumerate(A):
                ce, grad, meta = cpu.risk_and_grad(row.detach().cpu().numpy(), name, expected[name])
                self.compare(values[i], ce)
                self.compare(grads[i], grad)
                self.compare(risk.risk_and_grad(row, name, views[name])[2], meta)
            step = grads[1].detach() / grads[1].detach().square().sum()
            tiny = torch.stack([anchor - amount*step for amount in (1e-6, 1.0001e-6, 0.)])
            small, _, _ = risk.batch_risk(tiny, name, views[name], gradient=False)
            oracle = [cpu.risk_and_grad(a.cpu().numpy(), name, expected[name])[0] for a in tiny]
            self.compare(small, oracle)
            self.assertEqual(small.argsort().tolist(), np.argsort(oracle).tolist())
            self.assertEqual(int(small.argmin()), 1)
        sample = (views["P1"]["means"], views["P1"]["labels"])
        values, grads, _ = risk.batch_risk(A, "P5", sample)
        audit, oracle, _ = truth._p5(A, sample)
        torch.testing.assert_close(values, audit, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(grads, oracle, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(grads, torch.autograd.grad(values.sum(), A)[0], atol=1e-12, rtol=1e-12)

    def test_all_branches_against_autograd_and_small_gain_order(self):
        self._gradients("cpu")

    def test_single_and_double_kinks(self):
        _, views, _ = cohort("cpu")
        a = risk.expand_anchor(views["REF"]["Astar"], 9)
        view = views["P4"]
        view["correction"].zero_()
        view["correction"][0, 0] = 1.
        view["correction"][1, 0] = -1.
        a[:2, 0] = 0.
        view["beta"].zero_()
        for row, factor in ((a, 1.), (torch.zeros_like(a), 0.)):
            _, g, info = risk.risk_and_grad(row, "P4", view)
            _, g2, _ = risk.risk_and_grad(row, "P2", views["P2"])
            self.assertEqual(info["branch"], "boundary")
            torch.testing.assert_close(g-g2, factor*risk.expand_correction(view, 9)[0])

    def _sealed(self, device):
        case = fixtures.TrueCohortTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        batches = [(ids, torch.from_numpy(x).to(device), torch.as_tensor(y, device=device, dtype=torch.long))
                   for ids, x, y in case.batches]
        folders = [case.root/f"T{t}" for t in range(3)]
        expected = old_truth.truth_stage(case.root, 2, case.batches)
        scores = case.root/"scores-T2"
        heads = risk.load_heads(folders[-1], device)
        self.assertEqual(heads[1].device, torch.device(device))
        for name in io.ARMS:
            locked = json.loads((scores/f"{name}.json").read_text())
            self.compare(risk.score_arm(folders, name, device, 2, heads), locked)
        for chunk in (1, 2):
            actual = truth.truth_stage(case.root, 2, batches, device, chunk)
            json.dumps(actual, allow_nan=False)
            self.compare(actual, expected)
        with self.assertRaises(ValueError):
            truth.truth_stage(case.root, 2, batches[::-1], device, 2)
        file = scores/"D.json"
        lock = json.loads(file.read_text())
        lock[case.keep][0]["value"] = float("nan")
        file.write_text(json.dumps(lock))
        with self.assertRaises((ArithmeticError, ValueError)):
            truth.truth_stage(case.root, 2, batches, device, 2)

    def test_sealed_all_arms_and_p6_match_original_json(self):
        self._sealed("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_archive_all_arms_and_p6(self):
        self._archive_and_bounds("cuda:0")
        self._gradients("cuda:0")
        self._sealed("cuda:0")
