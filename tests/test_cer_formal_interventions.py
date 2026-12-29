"""Check post-lock connection effects against direct FP64 masked classifiers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from utils import cer_formal_interventions as interventions
from utils import cer_formal_study as study
from utils.cer_formal_interventions import measure
from utils.cer_formal_probes import Probes
from utils.cer_snapshot import read


def direct(z, w, y, classes, n_old):
    scores = z @ w.T
    order = np.argsort(classes)
    win = order[scores[:, order].argmax(1)]
    index = np.arange(len(y)), y
    true = scores[index]
    ce = np.logaddexp.reduce(scores, axis=1) - true
    scores[index] = -np.inf
    kind = np.where(win == y, 0, 1 + 2*(y >= n_old) + (win >= n_old))
    return win == y, ce, true-scores.max(1), true-scores[:, :n_old].max(1), kind


class Interventions(unittest.TestCase):
    def fixture(self, device="cpu"):
        rng = np.random.default_rng(51)
        tensor = lambda a: torch.as_tensor(a, device=device, dtype=torch.float64)
        # Two chunks of edges. Original classes and image labels are deliberately unordered.
        classes = [11, 1, 6, 3, 7, 8]
        U = tensor(rng.standard_normal((60, 11)))
        W = tensor(rng.standard_normal((6, 60)))
        end = W.clone()
        end[:, ::3] = 0
        x = tensor(rng.standard_normal((21, 11)))
        y = torch.tensor(rng.permutation(21) % 6, device=device)
        return U, W, end, x, y, classes, 3, rng.permutation(60) + 100

    def compare(self, args, closing=None):
        frozen = [v.clone() for v in args[:5]]
        observed = measure(*args, closing=closing)
        json.dumps(observed, allow_nan=False)
        for v, copy in zip(args[:5], frozen):
            self.assertTrue(torch.equal(v, copy))
        U, W, final, x, y = (a.cpu().numpy() for a in frozen)
        classes, n, ids = args[5:]
        start = 10*n
        z = x @ U.T
        base = direct(z, W, y, classes, n)
        old = y < n

        def counterfactual(i, j):
            masked = W.copy()
            masked[i, j] = 0
            check = direct(z, masked, y, classes, n)
            return (base[0] & ~check[0], check[0] & ~base[0], check[1]-base[1],
                    base[2]-check[2], base[3]-check[3], check[4])

        active = W[:n, start:] != 0
        if closing is not None:
            active &= closing.cpu().numpy()
        surviving = final[:n, start:] != 0
        for name, mask in (("all", active), ("cleared", active & ~surviving),
                           ("retained", active & surviving)):
            i, j = np.nonzero(mask)
            g, b, ce, margin, rival, errors = counterfactual(i, j+start)
            group = observed[name]
            self.assertEqual(group["connections"], len(i))
            for kind, key in enumerate(("OO", "ON", "NO", "NN"), 1):
                delta = (base[4] == kind).sum() - (errors == kind).sum()
                self.assertEqual(group["error_delta"][key], delta)
            for key, sel in (("old", old), ("new", ~old)):
                item = group[key]
                self.assertEqual(item["n"], sel.sum())
                self.assertEqual(item["rescued"], g[sel].sum())
                self.assertEqual(item["damaged"], b[sel].sum())
                self.assertEqual(item["net"], g[sel].sum()-b[sel].sum())
                self.assertAlmostEqual(item["ce_gain"], ce[sel].mean(), places=11)
                self.assertAlmostEqual(item["margin_gain"], margin[sel].mean(), places=11)
                self.assertAlmostEqual(item["old_rival_margin_gain"], rival[sel].mean(), places=11)
        links = observed["links"]
        self.assertEqual(len(links["rows"]), active.sum())
        for (i, col), values in zip(zip(*np.nonzero(active)), links["rows"], strict=True):
            row = dict(zip(links["fields"], values, strict=True))
            j = start + col
            g, b, ce, *_ = counterfactual(i, j)
            self.assertEqual(row["class_id"], classes[i])
            self.assertEqual(row["concept_id"], ids[j])
            self.assertEqual(row["weight"], W[i, j])
            self.assertEqual(row["final_weight"], final[i, j])
            self.assertAlmostEqual(row["own_mean"], W[i, j]*z[y == i, j].mean(), places=10)
            for key, sel in (("old", old), ("new", ~old)):
                self.assertAlmostEqual(row[key+"_ce_gain"], ce[sel].mean(), places=10)
                self.assertEqual(row[key+"_rescued"], g[sel].sum())
                self.assertEqual(row[key+"_damaged"], b[sel].sum())
        return observed

    def test_each_link_and_joint_match_direct_reforward(self):
        self.assertEqual(self.compare(self.fixture())["scope"], "active")

    def test_closing_now_does_not_imply_still_zero_at_endpoint(self):
        args = self.fixture()
        mask = torch.zeros(3, 30, dtype=torch.bool)
        mask[1, :2] = True
        row = self.compare(args, mask)
        self.assertEqual(row["scope"], "closing_next")
        self.assertEqual(row["retained"]["connections"], 1)
        self.assertEqual(row["cleared"]["connections"], 1)
        self.assertEqual(self.compare(args, ~torch.ones_like(mask))["links"]["rows"], [])

    def test_same_step_shares_checkpoint_and_forward_including_tail(self):
        U, W, _, x, y, classes, n, ids = self.fixture()
        U = torch.nn.functional.normalize(U)
        final = W.clone()
        final[0, 30] = 0.
        probes = Probes(n)
        probes.observe(U, W, final)
        probes.finish_epoch(121)
        audit = dict(life={}, probes=probes.finish(), initial={}, rank_initial={}, rank_final={})
        self.assertEqual(set(audit["probes"]), {"closing-tail", "active-tail"})
        state = dict(model=dict(active=ids, W=final), classes=classes)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"models").mkdir()
            study.store(folder, state, n, audit, None)
            manifest = read(folder/"optimization.json")["probes"]
            self.assertEqual(len(list((folder/"models").glob("*.npz"))), 1)
            self.assertEqual(len({r["checkpoint"] for r in manifest.values()}), 1)
            with patch.object(interventions, "_decision", wraps=interventions._decision) as calls:
                reports = list(study._measured(folder, state["model"], manifest, x, y, classes, n))
                # Intact, all, retained, one closing. Neither an empty mask nor
                # another view of the same closing causes an extra decision.
                self.assertEqual(calls.call_count, 4)
            self.assertEqual(len(reports), 2)
            for name, raw, info in reports:
                mask = None if name == "active-tail" else torch.as_tensor(raw)
                self.assertEqual(info, self.compare((U, W, final, x, y, classes, n, ids), mask))

    def test_single_edge_and_identical_masks_share_work_without_changing_ties(self):
        U = torch.eye(30, dtype=torch.float64)
        W = torch.zeros((3, 30), dtype=torch.float64)
        W[0, 20] = 1.
        W[1, 1] = 1.
        x = torch.ones((3, 30), dtype=torch.float64)
        args = U, W, W*0, x, torch.arange(3), [1, 2, 3], 2, np.arange(30)
        one = W[:2, 20:] != 0
        with patch.object(interventions, "_decision", wraps=interventions._decision) as calls:
            results = interventions.measure_sets(*args, {"all": None, "one": one})
            self.assertEqual(calls.call_count, 2)
        self.assertEqual(results["one"], self.compare(args, one))
        self.assertEqual(results["all"], self.compare(args))

    def test_exact_ties_and_extreme_scores(self):
        U = torch.eye(30, dtype=torch.float64)
        W = torch.zeros((3, 30), dtype=torch.float64)
        W[0, 20], W[1, 21] = 1000., 1000.
        x = torch.zeros((6, 30), dtype=torch.float64)
        x[:, 20:22] = torch.tensor([[1, 1], [1, 0], [0, -1], [-1, 0], [0, 1], [1, -1]])
        args = U, W, W.clone(), x, torch.tensor([1, 2, 2, 0, 0, 1]), [3, 1, 2], 2, np.arange(30)
        self.compare(args)

    def test_two_single_removals_can_both_be_neutral_with_nonzero_joint_gain(self):
        U = torch.eye(20, dtype=torch.float64)
        W = torch.zeros((2, 20), dtype=torch.float64)
        W[0, 10:12] = 1.
        W[1, 1] = .5
        info = measure(U, W, W*0, torch.ones((2, 20), dtype=torch.float64),
                       torch.arange(2), [0, 1], 1, np.arange(20))
        self.assertEqual(info["all"]["old"]["rescued"], 1)
        self.assertEqual(info["all"]["new"]["damaged"], 1)
        self.assertNotIn("old_rival_margin_gain", info["all"]["old"])
        for raw in info["links"]["rows"]:
            row = dict(zip(info["links"]["fields"], raw))
            self.assertEqual(row["old_rescued"] + row["new_damaged"], 0)

    def test_reject_wrong_concept_identity_and_invalid_closing_mask(self):
        args = self.fixture()
        args[1][0, 30] = 0
        with self.assertRaises(ValueError):
            measure(*args, closing=torch.ones(3, 30, dtype=torch.bool))
        with self.assertRaises(ValueError):
            measure(*args, closing=torch.ones(3, 29, dtype=torch.bool))
        args[-1][1] = args[-1][0]
        with self.assertRaises(ValueError):
            measure(*args)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_masking_matches_numpy(self):
        self.compare(self.fixture("cuda:0"))
        args = self.fixture("cuda:0")
        mask = torch.zeros((3, 30), device="cuda:0", dtype=torch.bool)
        mask[1, 0] = True
        grouped = interventions.measure_sets(*args, {"all": None, "closing": mask})
        reference = self.compare(args, mask)
        self.assertEqual(grouped["closing"]["all"], reference["all"])
        np.testing.assert_allclose(grouped["closing"]["links"]["rows"], reference["links"]["rows"],
                                   atol=1e-12, rtol=1e-12)
