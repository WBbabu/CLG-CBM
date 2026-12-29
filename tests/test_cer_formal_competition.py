"""Synthetic traces with original class IDs, changing row order and recurring errors."""
from copy import deepcopy
import json
import unittest

import numpy as np
import torch

from utils import cer_formal_competition as comp


def trajectory():
    tasks = [[11, 4], [8, 7], [3], [6], [9]]
    # Each sample starts at its own birth. Two rows end with the same wrong
    # rival, but only the first stays wrong to it at every checkpoint.
    paths = [
        (11, [4, 4, 4, 4, 4]), (4, [4]*5),
        (8, [11, 11, 11, 11]), (8, [4, 8, 11, 4]),
        (8, [4, 8, 8, 8]), (8, [11, 7, 7, 7]),
        (8, [4, 3, 3, 3]), (8, [4, 3, 6, 9]),
        (7, [8, 7, 7, 7]), (7, [7, 8, 8, 8]),
        (3, [3, 3, 3]), (6, [6, 6]), (9, [3]),
    ]
    reports, predictions, counts = [], [], []
    for t, task in enumerate(tasks):
        labels = sum(tasks[:t+1], [])
        h = len(labels)-len(task)
        reports.append(dict(task=t, n_old=h, classes=labels))
        data = [(100+i, c, seq[t-len(tasks)+len(seq)]) for i, (c, seq) in enumerate(paths)
                if t >= len(tasks)-len(seq)]
        rows = np.random.default_rng(17+t).permutation(data)
        predictions.append(dict(sample_id=rows[:, 0], true_class=rows[:, 1], pred_class=rows[:, 2]))
        table = np.eye(len(labels), dtype=int)[h:].tolist()
        counts.append(dict(classes=labels, arriving=task, counts=table))
    counts[1]["counts"] = [[2, 2, 3, 0], [3, 0, 0, 2]]
    return reports, predictions, counts


class FormalCompetition(unittest.TestCase):
    def test_exact_no_partition_and_recurrence(self):
        reports, preds, counts = trajectory()
        info, rows = comp.analyze(reports, preds)
        self.assertEqual(info["transfer"], [])
        self.assertEqual((info["no_born"], info["no_censored"]), (7, 1))
        self.assertEqual(len(rows), 6*4+1)
        self.assertTrue(all(tuple(row) == comp.TRACK_FIELDS for row in rows))
        end = info["no_final"]
        self.assertEqual(end, dict(n=6, recovered=1, OO_same=2, OO_other_birth=1, OO_later=1,
                                   ON=1, OO=4, continuous_same=1, repair=0, relapse=0,
                                   wrong_after_repair=1))
        self.assertEqual(info["no_by_birth"][0], dict(end, birth=1))
        self.assertEqual(info["no_by_task"][1]["repair"], 2)
        self.assertEqual(info["no_by_task"][2]["relapse"], 1)
        self.assertEqual(info["no_by_task"][1]["ON"], 2)
        relapsed = [r for r in rows if r["sample_id"] == 103]
        self.assertEqual([r["state"] for r in relapsed], ["NO","recovered","OO_other_birth","OO_same"])
        self.assertEqual([r["first_repair_task"] for r in relapsed], [None, 2, 2, 2])
        self.assertFalse(relapsed[-1]["continuous_same"])
        self.assertEqual(comp.analyze(reports, preds, counts)[1], rows)
        json.dumps((info, rows), allow_nan=False)

    def test_training_only_forecasts_and_unavailable_rivals(self):
        reports, preds, counts = trajectory()
        prior = deepcopy(counts)
        info, _ = comp.analyze(reports, preds, counts)
        self.assertEqual(counts, prior)
        result = info["transfer"][1]
        all_errors = result["birth_all"]
        self.assertEqual(all_errors["train_errors"], 7)
        self.assertEqual(all_errors["coverage"], 6/7)
        self.assertEqual(all_errors["top1"], 4/7)  # Tie of 4 and 11 goes to original ID 4.
        self.assertEqual(all_errors["top3"], 6/7)
        self.assertEqual(all_errors["paired_frequency_top1"], 2/7)
        self.assertEqual(all_errors["paired_errors"], 7)
        self.assertEqual(all_errors["support"]["5"], dict(pairs=0, errors=0))
        self.assertEqual(result["birth_NO"]["top1"], 4/6)
        self.assertEqual(result["final_same"]["errors"], 2)
        self.assertEqual(result["final_seen"]["errors"], 4)
        self.assertEqual(result["final_unseen_errors"], 2)
        self.assertEqual(result["final_coverage"], 2/6)
        self.assertNotIn("final_seen", info["transfer"][-1])
        self.assertEqual(info["transfer"][-1]["birth_NO"]["top1"], 0.)
        self.assertIsNone(info["transfer"][-1]["birth_NO"]["paired_top1"])
        self.assertIsNone(info["transfer"][2]["birth_all"]["coverage"])
        self.assertIsNone(info["transfer"][0]["birth_all"]["pair_precision"])
        self.assertNotIn("birth_NO", info["transfer"][0])
        json.dumps(info, allow_nan=False)

    def test_unsigned_ranks_empty_support_and_last_birth(self):
        reports, preds, counts = trajectory()
        counts[1]["counts"] = np.array([[3, 2, 2, 0], [2, 3, 0, 0]], dtype=np.uint32)
        for rec in preds:
            for key in rec:
                rec[key] = rec[key].astype(np.uint32)
        info, rows = comp.analyze(reports[:2], preds[:2], counts[:2])
        self.assertEqual(info["no_censored"], 6)
        self.assertEqual(info["no_final"]["n"], 0)
        self.assertEqual(len(rows), 6)
        self.assertEqual(info["transfer"][1]["birth_NO"]["top1"], 2/6)
        self.assertEqual(info["transfer"][1]["birth_NO"]["paired_frequency_top1"], 4/6)
        for invalid in (np.ones((2, 4), dtype=bool), np.full((2, 4), 2**63, dtype=np.uint64)):
            counts[1]["counts"] = invalid
            with self.assertRaises(ValueError):
                comp.analyze(reports, preds, counts)
        preds[1]["sample_id"] = preds[1]["sample_id"].astype(bool)
        with self.assertRaises(ValueError):
            comp.analyze(reports, preds)

    def test_no_errors_and_reject_drift(self):
        reports, preds, counts = trajectory()
        info, rows = comp.analyze(reports[:1], preds[:1], counts[:1])
        self.assertEqual((info["no_final"]["n"], rows), (0, []))
        for field, value in (("sample_id", 10001), ("true_class", 10001), ("pred_class", 9)):
            altered = deepcopy(preds)
            altered[2][field][0] = value
            with self.assertRaises(ValueError):
                comp.analyze(reports, altered, counts)
        for key, value in (("arriving", [7, 8]), ("classes", [4, 11, 8, 7]),
                           ("counts", [[-1, 0, 9, 0], [0, 2, 0, 8]])):
            bad = deepcopy(counts)
            bad[1][key] = value
            with self.assertRaises(ValueError):
                comp.analyze(reports, preds, bad)

    def check_table(self, device):
        classes = [11, 4, 8, 7]
        U = torch.eye(4, device=device, dtype=torch.float64)
        x = U[[1, 0, 3, 2, 3]].clone()
        x[-1].zero_()
        labels = torch.tensor([2, 2, 2, 3, 3], device=device)
        table = comp.training_counts(U, U, x, labels, classes, 2)
        self.assertEqual(table, dict(classes=classes, arriving=[8,7],
                                     counts=[[1,1,0,1], [0,1,1,0]]))
        labels[1] = 0
        with self.assertRaises(ValueError):
            comp.training_counts(U, U, x, labels, classes, 2)

    def test_counts_current_only_and_ties(self):
        self.check_table("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_training_counts(self):
        self.check_table("cuda:0")
