"""Proposal diagnostics on synthetic inputs. No changes to any action or score."""
from copy import deepcopy
import json
import unittest

import numpy as np

from models.cer_e0 import ConceptPool
from utils.cer_proxy_candidates import add_words, propose_common, sparse_scores
from utils.cer_proxy_panel import panel, matched
from utils.cer_statistics import unit_rows


class PanelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(390)
        self.pool = ConceptPool()
        for t in (0, 1):
            terms = [(2*t + j%2, "kind", f"concept {j+20*t}") for j in range(20)]
            add_words(self.pool, t, terms, unit_rows(rng.normal(size=(20, 5))))
        self.active = np.array([0, 1, 20, 21])
        self.allowed = np.arange(40)
        self.U = self.pool.axes[self.active]
        self.W = np.zeros((4, 4))
        self.x = unit_rows(rng.normal(size=(23, 5)))
        self.y = np.repeat([2, 3], [10, 13])

    def check(self):
        args = (self.U, self.W, self.active, self.pool, self.allowed)
        specs = propose_common(*args, 2, self.x, self.y, 2, 1993)
        frozen = deepcopy(specs)
        w = self.W.copy()
        report = panel(*args, self.x, self.y, 2, 1, specs)
        self.assertEqual(specs, frozen)
        np.testing.assert_array_equal(w, self.W)
        json.dumps(report, allow_nan=False)
        return report

    def test_zero_rows_certify_unchanged_top_two(self):
        report = self.check()
        self.assertEqual(report["free_by_birth"], {0: 18, 1: 18})
        self.assertEqual(report["free_current_share"], .5)
        for slot in report["slots"]:
            self.assertTrue(slot["certified"])
            self.assertTrue(slot["top2_unchanged"])
            self.assertEqual(slot["relative_gradient"], 0.)
            self.assertEqual(slot["relative_scores"], 0.)
        self.assertAlmostEqual(report["between_rho"], 1.)

    def test_nonzero_deletion_agrees_with_direct_scores(self):
        self.W[:] = np.random.default_rng(724).normal(size=self.W.shape)
        report = self.check()
        free = np.setdiff1d(self.allowed, self.active)
        for slot in report["slots"]:
            scores = sparse_scores(self.U, self.W, slot["slot"], self.pool.axes[free],
                                   self.x, self.y, 2)
            np.testing.assert_array_equal(slot["top2"], free[np.lexsort((free, -scores))][:2])
            self.assertGreater(slot["relative_gradient"], 0.)
            if slot["certified"]:
                self.assertTrue(slot["top2_unchanged"])

    def test_all_ties_do_not_claim_certified_or_perfect_order(self):
        self.pool.axes[:] = self.pool.axes[0]
        report = self.check()
        self.assertIsNone(report["between_rho"])
        for slot in report["slots"]:
            self.assertFalse(slot["certified"])
            self.assertIsNone(slot["rho"])

    def test_require_same_slot_time_and_horizon(self):
        rows, truth = self.fixture()
        rows[-1]["budget"] = 5
        with self.assertRaises(ValueError):
            matched(rows, truth, 2)
        rows[-1]["budget"] = 20
        rows[-1]["spec"]["slot"] += 1
        with self.assertRaises(ValueError):
            matched(rows, truth, 2)

    @staticmethod
    def fixture():
        keep = dict(point="keep", epoch=15, budget=20, fit={"current_ce": 1.},
                    spec=dict(kind="keep"))
        truth = {"keep": {"value": 1.}}
        rows = [keep]
        for i, (born, sources) in enumerate([(0, [1, 2]), (2, [4]), (0, [2]), (1, [1])]):
            spec = dict(position=0, slot=10, word=i, score=4-i, born=born, sources=sources,
                        kind="swap", proposal="gradient" if i < 2 else "random")
            truth[str(i)] = {"value": 1.2 - i/10}
            rows.append(dict(point=str(i), epoch=15, budget=20, spec=spec,
                             fit={"current_ce": 1.+i/10}, feasible=i == 0))
        return rows, truth

    def test_one_slot_exact_time_and_source_matching(self):
        rows, truth = self.fixture()
        report = matched(rows, truth, 2)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["proposal"]["gradient"]["unique_sources"], 3)
        self.assertEqual(report["proposal"]["gradient"]["current"], 1)
        self.assertEqual(report["proposal"]["gradient"]["feasible"], 1)
        self.assertEqual(report["comparisons"]["all"]["tradeoff"], 4)
        self.assertEqual(report["comparisons"]["same_birth"]["pairs"], 1)
        self.assertEqual(report["comparisons"]["same_current"]["pairs"], 2)
        self.assertEqual(report["comparisons"]["same_source"]["pairs"], 2)
        self.assertEqual(report["comparisons"]["same_birth_source"]["pairs"], 1)
        self.assertAlmostEqual(report["slots"][0]["rho_old"], -1.)
        self.assertAlmostEqual(report["slots"][0]["rho_new"], 1.)

    def test_zero_denominators_and_exact_ties(self):
        rows, truth = self.fixture()
        for i, row in enumerate(rows[1:]):
            row["spec"]["sources"] = [i]
            row["fit"]["current_ce"] = 1.
        result = matched(rows, truth, 2)
        self.assertEqual(result["comparisons"]["all"]["new_ties"], 4)
        self.assertIsNone(result["comparisons"]["same_source"]["gradient_new_rate"])
        self.assertIsNone(result["slots"][0]["rho_new"])
