"""Paired, post-lock comparisons with no dataset or encoder."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import compare_cer as compare
import main_cer as runner
from tests.test_cer_formal_study import study_source


def pred(ids, labels, predicted):
    return dict(sample_id=np.asarray(ids), true_class=np.asarray(labels), pred_class=np.asarray(predicted))


class CompareTests(unittest.TestCase):
    def test_placement_only_excluded_and_dev_fingerprint_required(self):
        p = study_source("F0", True).p
        p["runtime"]["arch"] = dict(name="4090", capability=[8, 9], visible="0", uuid="first")
        q = deepcopy(p)
        q["runtime"]["arch"].update(visible="1", uuid="second")
        def key(protocol, dev):
            stage = runner._stage_identity(dict(identity={}, inputs={}, seed=1993),
                                           dict(eval_release=dev), pred([1], [7], [7]))
            return runner._pairing_hash(runner._pairing(protocol, [stage]))
        self.assertEqual(key(p, "A"), key(q, "A"))
        self.assertNotEqual(key(p, "A"), key(q, "B"))
        q["runtime"]["precision"] = "fp32"
        self.assertNotEqual(key(p, "A"), key(q, "A"))

    def test_no_uses_reference_cohort_and_last_birth_is_censored(self):
        labels = [8, 3, 5, 5, 5, 9]
        def record(values):
            return pred(range(len(values)), labels[:len(values)], values)
        a = [record([8,8]), record([8,3,8,3,5]), record([8,3,8,5,8,3])]
        b = [record([8,3]), record([8,3,5,8,8]), record([3,3,3,9,5,9])]
        reports = [dict(classes=[8,3], n_old=0), dict(classes=[8,3,5], n_old=2),
                   dict(classes=[8,3,5,9], n_old=3)]
        rows = compare._paired_stages(a, b, reports)
        final = rows[-1]
        self.assertEqual(rows[1]["fixed_NO"]["paired"]["n"], 0)
        self.assertEqual(final["old"]["net"], -1)
        self.assertEqual(final["birth_error"]["net"], -1)
        self.assertEqual(final["birth_correct"]["net"], 0)
        self.assertEqual(final["new"]["net"], 1)
        cohort = final["fixed_NO"]
        self.assertEqual([cohort[k] for k in ("common","only_F0","only_F1")], [1,1,1])
        self.assertEqual(cohort["F0"]["OO_same_F0"], 1)
        self.assertEqual(cohort["F1"]["OO_other"], 1)
        self.assertEqual(cohort["F1"]["ON"], 1)
        self.assertEqual(cohort["paired"]["n"], 2)
        b[-1]["sample_id"] = b[-1]["sample_id"][::-1]
        with self.assertRaisesRegex(ValueError, "pairing requires"):
            compare._paired_stages(a, b, reports)

    def test_comparison_rejects_mismatched_releases(self):
        def result(_, name):
            return {}, {"stages":[{"eval_release":name}]}, [], []
        with patch.object(compare, "_load", side_effect=result), self.assertRaisesRegex(ValueError, "T0.eval_release"):
            compare.compare(Path("a"), Path("b"))

    def test_sealed_pair_cli_and_disallow_ambiguous_or_tampered_inputs(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as folder, patch.object(compare, "BASE", Path(folder)):
            roots = []
            for name in ("F0","F1"):
                root = Path(folder)/"results"/"CER-CBM"/"formal"/name/(name+"-small")
                roots.append(root)
                src = study_source(name, True)
                with redirect_stdout(StringIO()):
                    runner.run(root, src.p, src)
            out = StringIO()
            with patch("sys.argv", ["compare_cer.py","--json"]), redirect_stdout(out):
                compare.main()
            summary = json.loads(out.getvalue())
            net = sum(row["new"]["net"] for row in summary["stages"][1:])
            self.assertEqual(net, summary["delta"]["new_correct"])
            self.assertEqual(summary["own_NO"]["F0"]["OO"], summary["stages"][-1]["fixed_NO"]["F0"]["OO"])
            self.assertAlmostEqual(summary["F1_minus_L90"]["all"]["delta_pp"],
                                   summary["F1"]["Last"]-summary["local"]["endpoints"]["L90"]["accuracy"])
            self.assertIn("links", summary)
            for item in summary["links"].values():
                n = item["totals"]["cleared"]
                self.assertEqual(n, sum(item["single_link_net"]["old"].values()))
            with self.assertRaises(ValueError):
                compare.compare(*reversed(roots))
            other = roots[0].parent/"F0-extra"/"summary"
            other.mkdir(parents=True)
            (other/"manifest.json").touch()
            with self.assertRaisesRegex(ValueError, "explicitly"):
                compare._unique("F0")
            with (roots[0]/"eval"/"T2"/"L90.npz").open("ab") as f:
                f.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "invalid sealed unit"):
                compare.compare(*roots)
