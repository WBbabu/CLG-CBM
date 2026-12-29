import unittest
from dataclasses import replace

import numpy as np

from cer_synthetic import fixture
from utils.cer_competition import (Deletions, DegenerateMargin, basis, build_graph,
                                   exchange_support, margins, no_row_effects, semantic_audit, slopes, tally,
                                   within_metric)
from utils.cer_snapshot import check_support, refit
from utils.cer_statistics import ridge


class CompetitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s, cls.names = fixture(n=9)
        cls.graph = build_graph(cls.s)
        cls.audit = semantic_audit(cls.s, cls.names)

    def test_directed_graph(self):
        s, graph = self.s, self.graph
        a = s.base.weight @ s.axes
        m, _, scores = margins(s.stats, a, s.base.bias, graph.metric)
        n = s.n_old
        for i, ranked in enumerate(graph.rivals):
            key = -scores[i] if i < n else m[i]
            expected = sorted(set(range(n))-{i}, key=lambda j: (key[j], s.base.classes[j]))
            self.assertEqual(expected, list(ranked))
            target = int(i >= n)
            self.assertEqual(set(expected[:5]), set(np.flatnonzero(graph.masks[target, i])))
            self.assertEqual(set(range(n, len(a)))-{i}, set(np.flatnonzero(graph.masks[2+target, i])))
        np.testing.assert_allclose(graph.weights.sum((1, 2)), 1.)
        self.assertFalse(graph.masks.any(0).diagonal().any())
        np.testing.assert_allclose(slopes(s.base, s.axes), a, atol=1e-14)

    def test_no_hybrids_match_full_row_replacements(self):
        s = self.s
        n = s.n_old
        ids, ledger = exchange_support(s, self.graph, self.audit)
        rebuilt = refit(s.stats, s.axes, ids, s.penalties)
        rows = no_row_effects(s, self.graph, rebuilt, ledger)
        for key, old, new in (("original", s.base, s.base), ("new_only", s.base, rebuilt),
                              ("old_only", rebuilt, s.base), ("both", rebuilt, rebuilt)):
            a = np.vstack([old.weight[:n], new.weight[n:]]) @ s.axes
            b = np.r_[old.bias[:n], new.bias[n:]]
            full = margins(s.stats, a, b, self.graph.metric)[0]
            self.assertAlmostEqual(np.mean([r[key] for r in rows]), self.graph.groups(full)[1])
            for i, row in enumerate(rows, n):
                self.assertAlmostEqual(row[key], full[i, self.graph.masks[1, i]].mean())
        for row in rows:
            self.assertAlmostEqual(row["delta"], row["new_delta"]+row["old_delta"]+row["interaction"])
            self.assertAlmostEqual(row["delta"], row["new_share"]+row["old_share"])
            self.assertAlmostEqual(row["delta"], row["own_score"]+row["rival_score"]+row["scaling"])
            self.assertLessEqual(row["retained_top_k"], row["k"])

    def test_no_counterfactual_no_swaps(self):
        _, ledger = exchange_support(self.s, self.graph, self.audit, cap=0)
        rows = no_row_effects(self.s, self.graph, self.s.base, ledger)
        for row in rows:
            self.assertEqual(row["delta"], 0.)
            self.assertEqual(row["new_cross"]+row["rival_cross"], 0)
            self.assertEqual(row["retained_top_k"], row["k"])

    def test_degenerate_covariance_or_pair(self):
        bad = replace(self.s.stats, second=-self.s.stats.second)
        with self.assertRaises(ValueError):
            within_metric(bad)
        with self.assertRaises(DegenerateMargin):
            margins(self.s.stats, np.zeros_like(self.s.stats.means), self.s.base.bias, self.graph.metric)

    def test_one_support_two_penalties(self):
        s = self.s
        ids = (s.base.support[0],)*len(s.stats.classes)
        self.assertRaises(ValueError, check_support, ((1,)*32,), 1, 50)
        self.assertRaises(ValueError, check_support, ((-1,)+ids[0][1:],), 1, 90)
        p = np.geomspace(.0001, .1, len(ids))
        head = refit(s.stats, s.axes, ids, p)
        for i, row in enumerate(ids):
            w, b, _ = ridge(s.stats, s.axes[list(row)], [i], fixed_penalty=p[i])
            np.testing.assert_allclose(w[0], head.weight[i, row])
            self.assertAlmostEqual(b[0], head.bias[i])

    def test_fisher_direct_recomputation(self):
        s = self.s
        L = self.graph.metric
        chol = np.linalg.cholesky(L)
        raw = s.axes[:32]
        delta = (s.stats.means[:4]-s.stats.means[-1]).T

        def direct(rows):
            y = rows @ delta
            return (y * (np.linalg.pinv(rows @ L @ rows.T) @ y)).sum(0)
        for rows in (raw, np.vstack((raw[:-1], raw[0]))):
            model = Deletions(rows @ chol, np.linalg.solve(chol, delta))
            np.testing.assert_allclose(model.fisher, direct(rows), atol=1e-10)
            values, excluded = model.exchanges(s.axes[36:38] @ chol, np.arange(32))
            self.assertFalse(excluded.any())
            for i in range(2):
                for k in range(32):
                    test = rows.copy()
                    test[k] = s.axes[36+i]
                    np.testing.assert_allclose(values[i, k], direct(test), atol=1e-10)
            _, duplicate = model.exchanges(rows[[0]] @ chol, np.array([1]))
            self.assertTrue(duplicate[0, 0])

    def test_near_duplicate(self):
        eye = np.eye(35)
        model = Deletions(eye[:32], eye[:, :2])
        _, flags = model.exchanges(eye[:1]+eye[32:33]*1e-4, np.array([1]))
        self.assertTrue(flags[0, 0])
        self.assertEqual(len(basis(np.vstack([eye[:2], eye[1]]))), 2)

    def test_semantic_exclusions(self):
        s = self.s
        words = list(s.words)
        words[0] = dict(words[0], text="depicts "+self.names[s.stats.classes[-1]])
        words[1] = dict(words[1], flags=["check_nonvisual"])
        words[2] = dict(words[2], text="class999")
        axes = s.axes.copy()
        axes[3] = -s.text[3]
        change = replace(s, words=tuple(words), axes=axes)
        out = semantic_audit(change, {**self.names, 999: "class999"})
        self.assertEqual(list(out["flags"][:4]), [1, 2, 0, 24])
        self.assertAlmostEqual(out["response_cosine"][3], -1)
        self.assertAlmostEqual(out["centered_cosine"][3], -1)

    def test_reject_histogram(self):
        hist = np.bincount([0, 1, 3, 3, 32, 64, 128, 192], minlength=256)
        row = tally(hist)
        self.assertEqual(row["multiple"], 3)
        self.assertEqual(row["exclusive"]["class_name"], 1)
        self.assertEqual(row["independent"]["nonvisual"], 2)
        self.assertEqual(row["first_reject"]["nonvisual"], 0)
        self.assertEqual(row["undefined_gain"], 1)
        self.assertEqual(row["feasible"]+sum(row["first_reject"].values()), len(hist.nonzero()[0])+1)

    def test_block_invariance_states_and_no_cycles(self):
        s, names = fixture()
        g = build_graph(s)
        audit = semantic_audit(s, names)
        out, report = exchange_support(s, g, audit, block=7)
        self.assertEqual(out, exchange_support(s, g, audit, block=200)[0])
        prefix = exchange_support(s, g, audit, cap=1)[0]
        self.assertTrue(all(v > 0 for v in report["rates"]["all"]["states"].values()))
        self.assertGreater(report["rates"]["old"]["later"], 0)
        self.assertEqual(report["rates"]["new"]["later"], 0)
        for i, row in enumerate(report["rows"]):
            initial = set(s.base.support[i])
            self.assertEqual(len(set(out[i])), 32)
            self.assertEqual(len(row["path"]), len(set(out[i])-initial))
            self.assertLessEqual(len(row["path"]), 4)
            for r, step in enumerate(row["path"]):
                self.assertNotIn(step["incoming"], initial)
                self.assertIn(step["outgoing"], initial)
                self.assertGreater(step["delta_u"], 0)
                self.assertGreater(step["delta_j"], 0)
                self.assertEqual(row["rounds"][r]["counts"]["total"], (len(s.axes)-32-r)*(32-r))
                if not r:
                    self.assertEqual(tuple(step["prefix"]), prefix[i])

    def test_all_unsafe(self):
        out, ledger = exchange_support(self.s, self.graph,
                                       dict(self.audit, flags=np.ones(len(self.s.text), dtype=int)))
        self.assertEqual(out, self.s.base.support)
        self.assertTrue(all(row["stop"] == "no_feasible_gain" for row in ledger["rows"]))

    def test_t0_learned_can_receive_unlearned(self):
        s = self.s
        learned = np.full(len(s.text), -1, int)
        learned[list(s.base.support[0])] = 0
        s = replace(s, learned_at=learned)
        _, ledger = exchange_support(s, self.graph, semantic_audit(s, self.names))
        self.assertEqual(ledger["rows"][0]["path"][0]["state"], "LU")
        self.assertIsNone(ledger["rows"][0]["rounds"][0]["matched_best"])
