"""Locked formal evaluation. Only small constructed bottleneck responses are used."""
import json
import unittest

import numpy as np
import torch

from utils import cer_formal_eval as evaluation
from utils import cer_metrics


class FormalEvaluation(unittest.TestCase):
    def stage(self, t, *, diagnostics=False, device="cpu", zero=False):
        tasks = [[11, 4], [8], [2]][:t+1]
        classes = sum(tasks, [])
        k = len(classes)
        labels = np.repeat(np.arange(k), 2)
        winners = [[1, 0, 1, 1], [0, 2, 0, 1, 0, 2], [0, 0, 1, 3, 2, 2, 3, 1]][t]
        x = np.zeros((len(labels), 4))
        x[np.arange(len(labels)), labels] = .5
        x[np.arange(len(labels)), winners] = 1.
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        # Test input order changes every task, including interleaved new and old rows.
        p = np.random.default_rng(500+t).permutation(len(x))
        U = torch.eye(4, device=device, dtype=torch.float64)[:k]
        W = torch.eye(k, device=device, dtype=torch.float64)
        if zero:
            W.zero_()
        args = (U, W, torch.tensor(x[p], device=device), torch.tensor(labels[p], device=device,
                dtype=torch.long), p+100, classes, k-len(tasks[-1]))
        records = [dict(id=j, text=f"term {j}", born=b) for j, b in enumerate([0, 0, 1, 2][:k])]
        kwargs = dict(tasks=tasks, active=np.arange(k), records=records, diagnostics=diagnostics)
        return args, kwargs

    def run_stage(self, t, **options):
        args, kwargs = self.stage(t, **options)
        return evaluation.evaluate(*args, **kwargs)

    def test_single_task_uses_original_class_ids_and_no_incremental_metrics(self):
        report, pred = self.run_stage(0, zero=True, diagnostics=True)
        np.testing.assert_array_equal(pred["pred_class"], [4]*4)
        np.testing.assert_array_equal(pred["strongest_id"], [-1]*4)
        self.assertEqual(report["errors"], {"base": 2})
        self.assertEqual(report["concepts"]["empty_rows"], 2)
        self.assertIsNone(report["concepts"]["strongest_by_class"]["11"])
        summary = evaluation.summarize([report], [pred])
        self.assertEqual(summary["accuracy_matrix"], [[50.]])
        for key in ("Old", "New", "A_inc", "BWT", "Forgetting"):
            self.assertIsNone(summary[key])
        self.assertEqual(summary["new_n"], 0)
        self.assertIsNone(evaluation.per_task([report], summary)[0]["OO"])

    def test_predictions_match_independent_bottleneck_and_error_partition(self):
        args, kwargs = self.stage(1, diagnostics=True)
        report, pred = evaluation.evaluate(*args, **kwargs)
        U, W, x, y, ids, classes, n = args
        scores = (x.numpy() @ U.numpy().T) @ W.numpy().T
        ref, totals = cer_metrics.predictions(ids, np.asarray(classes)[y.numpy()], classes, scores, n)
        for key, expected in ref.items():
            np.testing.assert_array_equal(pred[key], expected, err_msg=key)
        for key in ("accuracy", "correct", "errors", "old", "new"):
            self.assertEqual(report[key], totals[key])
        self.assertEqual(report["errors"], dict(OO=1, ON=1, NO=1, NN=0))
        self.assertEqual(report["old"]["within"], 75.)
        self.assertEqual(report["new"]["within"], 100.)
        self.assertEqual(report["new"]["accuracy"], 50.)
        np.testing.assert_array_equal(pred["scores"], scores)
        np.testing.assert_array_equal(pred["strongest_id"], scores.argmax(1))
        mask = report["concepts"]["born_now_mask_to_intact"]
        self.assertEqual(mask["all_rows"]["old"]["damaged"], 1)
        self.assertEqual(mask["all_rows"]["new"]["rescued"], 1)
        self.assertEqual(mask["old_rows"]["all"]["net"], 0)
        self.assertEqual(report["concepts"]["strongest_by_class"]["8"]["text"], "term 2")
        self.assertNotIn("scores", self.run_stage(1)[1])

    def test_history_and_trajectory_match_by_id_not_array_position(self):
        reports, predictions = zip(*(self.run_stage(t) for t in range(3)))
        summary = evaluation.summarize(reports, predictions)
        self.assertEqual(summary["accuracy_matrix"], [[75., None, None], [50., 50., None], [75., 100., 50.]])
        self.assertAlmostEqual(summary["A_avg"], 200/3)
        self.assertAlmostEqual(summary["Old"], 200/3)
        for key, value in dict(A_inc=62.5, New=50., Last=75., new_n=4, new_correct=2,
                               OO=1, ON=2, NO=2, NN=0, Forgetting=0., BWT=25.).items():
            self.assertEqual(summary[key], value, key)
        before, after = summary["history"][1:]
        self.assertEqual((before["recovered"], before["damaged"], before["net"]), (1, 2, -1))
        self.assertEqual((after["recovered"], after["damaged"], after["retained"], after["net"]), (2, 1, 3, 1))
        self.assertAlmostEqual(after["F_fixed"] + after["L_long"], -100/6)
        rows = evaluation.per_task(reports, summary)
        self.assertEqual((rows[1]["Forgetting"], rows[1]["BWT"]), (25., -25.))
        self.assertEqual(rows[2]["net"], 1)
        json.dumps((reports, summary, rows), allow_nan=False)
        predictions[2]["sample_id"][0] = predictions[2]["sample_id"][1]
        with self.assertRaises(ValueError):
            evaluation.summarize(reports, predictions)

    def test_newly_selected_historical_word_is_not_a_new_birth(self):
        args, kwargs = self.stage(1, diagnostics=True)
        kwargs["records"][2]["born"] = 0
        args[1][0, 2] = .2
        report, _ = evaluation.evaluate(*args, inherited=2, **kwargs)
        info = report["concepts"]
        self.assertEqual(info["readout"], dict(added=1, old_added=1, new_added=1,
                                               shared_added=1, old_born=0, shared_born=0,
                                               old_connections=1))
        self.assertEqual(info["born_now_mask_to_intact"]["all_rows"]["all"]["net"], 0)
        self.assertIn("added_mask_to_intact", info)

    def test_invalid_or_future_rows_are_not_scored(self):
        args, opts = self.stage(1)
        with self.assertRaises(ValueError):
            evaluation.evaluate(*args, **dict(opts, tasks=[[11, 4], [8], [2]]))
        with self.assertRaises(ValueError):
            evaluation.evaluate(*args, **dict(opts, active=np.array([0, 1, 1])))
        opts["records"][1]["born"] = 2
        with self.assertRaises(ValueError):
            evaluation.evaluate(*args, **opts)
        args, opts = self.stage(1)
        args[3][0] = 8
        with self.assertRaises(ValueError):
            evaluation.evaluate(*args, **opts)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_sample_and_prediction_order(self):
        cpu, pred = self.run_stage(2, diagnostics=True)
        gpu, actual = self.run_stage(2, diagnostics=True, device="cuda:0")
        for key in ("pred_class", "error_type", "sample_id", "fixed_correct", "strongest_id"):
            np.testing.assert_array_equal(actual[key], pred[key])
        self.assertEqual(cpu["errors"], gpu["errors"])
        self.assertEqual(cpu["cohort"], gpu["cohort"])
