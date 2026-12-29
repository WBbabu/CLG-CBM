from copy import deepcopy
import unittest

import numpy as np

from audit_cer_proxy import cohort_effects, paired
from run_cer_proxy import precommit
from utils.cer_metrics import predictions
from utils.cer_proxy_analysis import (ARMS, budget_check, compare, compare_set, decompose,
                                      opportunity_summary, paired_times, rank_stats)


def example(j, delta, slope, h):
    line = delta + slope
    value = j + min(max(0., line), h)
    branch = "lower" if line < 0 else "upper" if line > h else "interior"
    base = "upper" if delta > h else "interior"
    return dict(arms=dict(P2=j, P3=j+line, P4=value, D=j+min(delta, h)),
                l=line, delta=delta, branch=branch, d_branch=base, lower=j, upper=j+h)


class Audit(unittest.TestCase):
    def test_cross_branch_decomposition(self):
        cases = [example(.8, .14, v, .2) for v in (-.22, -.05, .12)]
        cases.append(example(.84, .14, -.03, .06))
        for a in cases:
            for b in cases:
                r = decompose(a, b)
                total = (a["arms"]["P4"]-b["arms"]["P4"])-(a["arms"]["P2"]-b["arms"]["P2"])
                self.assertAlmostEqual(total, r["slope_raw"]+r["clipping"])
                self.assertAlmostEqual(total, r["gap_clipped"]+r["slope_given_bound"])
                self.assertAlmostEqual(r["slope_clip_interaction"], r["clipping"]-r["gap_clipped"])
        self.assertNotEqual(decompose(cases[0], cases[-1])["gap_clipped"], 0.)
        with self.assertRaises(ArithmeticError):
            decompose(cases[0], dict(cases[0], delta=1.))

    def test_precommit_has_no_oracle_inputs(self):
        probes = [dict(point=p, spec=dict(kind=k), feasible=f, epoch=15, budget=5)
                  for p, k, f in [("k","keep",True), ("reset","reset",True),
                                  ("high","swap",False), ("next","swap",True)]]
        scores = {p: [dict(value=a), dict(value=b)]
                  for p, a, b in [("k", 2., 2.), ("high", .2, 6.), ("next", 1., 3.)]}
        result = precommit(probes, [25, 5], scores)
        self.assertEqual(result["k"], dict(raw="high", guarded="next"))

    def test_ties_zero_denominator_and_abstention(self):
        result = rank_stats([0], [0], 1, 1)
        self.assertIsNone(result["normalized"])
        self.assertIsNone(result["mae"])
        self.assertEqual(result["index"], 0)
        result = rank_stats([0, .1, -.1], [0, 1e-12, -1e-12], 1, 1)
        self.assertEqual(result["index"], 0)
        self.assertEqual(result["missed"], 1)
        self.assertIsNone(result["spearman"])
        result = rank_stats([0, -.1, .2], [0, .2, .1], 1, 1)
        self.assertEqual((result["positive"], result["reverse"]), (2, 1))
        self.assertAlmostEqual(result["normalized"], 1.)
        with self.assertRaises(ValueError):
            rank_stats([0, np.nan], [0, 0], 1, 1)

    def test_three_reversal_denominators(self):
        rows = [dict(point=k, feasible=True, spec=dict(kind="keep" if k == "k" else "swap"))
                for k in ("k", "a", "b", "c")]
        truth, held = {}, {}
        for k, exact, pred, dev, net in [("k",1,1,1,0), ("a",1.2,.8,1,0),
                                          ("b",.8,.9,1.1,0), ("c",.8,.7,.9,-1)]:
            truth[k] = dict(arms={a: pred for a in ARMS}, value=exact, cohorts=[])
            held[k] = dict(old_ce=dev, new_ce=1., errors={"NO":0},
                           pair={a: dict(net=net if a in ("old","birth_error") else 0)
                                 for a in ("new","old","birth_error","birth_correct")})
        result = compare_set(rows, truth, held)
        self.assertEqual(result["arms"]["P4"]["reverse"], 1)
        self.assertEqual(result["bridge"], dict(training_better=2, train_to_holdout=1,
                                                holdout_better=1, ce_to_accuracy=1))

    def test_birth_partition_and_wrong_to_wrong(self):
        ids = np.arange(6)
        cls = np.array([6, 2, 9, 4])
        truth = np.array([6, 2, 6, 2, 9, 4])
        def record(pred):
            return predictions(ids, truth, cls, np.eye(4)[pred], 2)[0]
        old = record([1, 1, 0, 2, 0, 3])
        new = record([0, 0, 0, 0, 2, 3])
        result = paired(old, new, cls, 2, np.array([0, 1, 1, 0, 0, 0], bool))
        self.assertEqual(result["birth_error"]["net"], 1)
        self.assertEqual(result["birth_correct"]["net"], -1)
        self.assertEqual(result["wrong_to_wrong"], 1)
        self.assertEqual(result["direct"]["NO"], 1)

    def test_budget_can_reverse_even_with_a_perfect_short_proxy(self):
        def group(h):
            return [dict(point=f"{h}-{j}", spec=dict(kind="swap" if j else "keep",
                                                     key=str(j) if j else "keep"))
                    for j in range(5)]
        truth, held = {}, {}
        for h, gains in ((5, [0,.2,.1,-.1,-.2]), (20, [0,-.2,-.1,.1,.2])):
            for r, gain in zip(group(h),gains):
                truth[r["point"]] = dict(value=1.-gain, arms=dict.fromkeys(ARMS,1.-gain))
                held[r["point"]] = dict(old_ce=1.-gain)
        report = budget_check(group(5), group(20), truth, held)
        self.assertEqual(report["flips"], 4)
        self.assertAlmostEqual(report["checks"]["P4"]["early_to_late"]["normalized"], 1.)
        self.assertAlmostEqual(report["checks"]["P4"]["late_to_late"]["normalized"], 0.)
        with self.assertRaises(ValueError):
            paired_times([], {})

    def test_wrong_label_without_type_change(self):
        classes = np.array([8, 6, 4, 2])
        def record(pred):
            return predictions(np.arange(4), np.array([8,2,6,2]), classes, np.eye(4)[pred], 3)[0]
        counts = paired(record([1,1,0,1]), record([2,2,3,1]), classes, 3, np.zeros(4, bool))
        self.assertEqual(counts["wrong_to_wrong"], 3)
        self.assertEqual(counts["wrong_type_change"], 1)
        self.assertEqual(counts["wrong_same_type_change"], 2)
        self.assertEqual(counts["old"]["net"]+counts["new"]["net"], 0)

    def test_birth_selection_does_not_report_global_outcomes_as_local(self):
        cls = np.arange(3)
        def rec(pred, ce):
            p = predictions(cls, cls, cls, np.eye(3)[pred], 2)[0]
            p["ce"] = np.array(ce)
            return p
        before = rec([1,1,2], [2.,1.,1.])
        after = rec([0,0,2], [1.,4.,1.])
        rows, truth, held = [], {}, {}
        for name, pred, risks in [("k",before,[2.,1.]), ("s",after,[1.,4.])]:
            birth = np.array([False,True,True])
            rows.append(dict(point=name, spec=dict(kind="keep" if name=="k" else "swap"), feasible=True))
            cells = [dict(example(v, .1, 0., .2), value=v, arms=dict.fromkeys(ARMS,v)) for v in risks]
            value = float(np.mean(risks))
            truth[name] = dict(cohorts=cells, value=value, arms=dict.fromkeys(ARMS,value))
            held[name] = dict(old_ce=value, new_ce=1., errors={"NO":0},
                              pair=paired(before, pred, cls, 2, birth),
                              cohorts=cohort_effects(before, pred, birth, [1,1]))
        a,b = [c["arms"]["P4"] for c in compare_set(rows,truth,held)["cohorts"]]
        self.assertEqual((a["pick"],b["pick"]), ("s","k"))
        self.assertEqual((a["holdout_ce_gain"],a["old_net"],a["birth_repair"]), (1.,1,1))
        full = a["global_at_pick"]
        self.assertEqual((full["holdout_ce_gain"],full["old_net"],full["birth_retention"]), (-1.,0,-1))

    def test_headroom_and_pairwise_correction(self):
        rows, truth, held = [], {}, {}
        for key, risk, p2, p4 in [("k",1.,1.,1.), ("a",.9,1.1,1.03), ("b",.95,1.2,1.1)]:
            rows.append(dict(point=key, spec=dict(kind="keep" if key=="k" else "swap"), feasible=True))
            truth[key] = dict(value=risk, arms=dict(dict.fromkeys(ARMS,p2),P4=p4), cohorts=[])
            held[key] = dict(old_ce=1., new_ce=1., errors={"NO":0},
                             pair={a: dict(net=0) for a in ("new","old","birth_error","birth_correct")})
        info = compare_set(rows,truth,held)["opportunity"]
        self.assertAlmostEqual(info["top_gap"],.05)
        self.assertAlmostEqual(info["closed"],.07)
        self.assertFalse(info["recovered"])
        empty = compare_set(rows[:1],truth,held)["opportunity"]
        self.assertIsNone(empty["top_gap"])
        summary = opportunity_summary([empty]*14+[info])
        self.assertEqual((summary["nonempty"], summary["p2_miss"], summary["hits_nonempty"]["P4"]), (1,1,0))

    def test_gate_is_not_a_single_run_or_low_coverage_pass(self):
        arm = dict(informative=15, positive=50, mae=.1, normalized=.2, reverse_rate=.1, coverage=.5,
                   selected_gain=.1, new_net=0, old_net=0, n=100)
        overall = {a: arm.copy() for a in ARMS}
        for a in ("P3","P4"):
            overall[a].update(mae=.08, normalized=.15)
        runs = [dict(plan=p, protocol=dict(version=1), overall=deepcopy(overall), guarded=deepcopy(overall),
                     by_age={"1":overall,"remote":overall}, extension={},
                     opportunity=dict(guarded=dict(nonempty=1, empty=14, p2_miss=0, changed=0)))
                for p in ("long1993","long1994","long1995","short1993")]
        self.assertEqual(compare(runs)["mechanism"], "eligible_for_review")
        for r in runs:
            r["guarded"]["P4"]["n"] = 1
        info = compare(runs)
        self.assertFalse(info["automatic_advance"])
        self.assertEqual(info["scope"], "proxy_estimation_only")
        self.assertEqual(info["protected_choice_evidence"]["long1993"]["status"], "no_p2_headroom")
        self.assertTrue(info["protected_choice_evidence"]["long1993"]["single_pool"])
        for r in runs[:2]:
            r["overall"]["D"]["normalized"] = .13
        self.assertEqual(compare(runs)["mechanism"], "failed")
        runs[0]["overall"]["P2"]["positive"] = 0
        self.assertEqual(compare(runs)["mechanism"], "insufficient")
        with self.assertRaises(ValueError):
            compare(runs[1:])
        runs[-1]["protocol"]["version"] = 2
        with self.assertRaises(ValueError):
            compare(runs)
