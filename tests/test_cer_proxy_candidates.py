"""Independent checks for frozen proposals, sparse marginal scores and actual refits."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from models.cer_e0 import ConceptPool
from utils import cer_proxy_candidates as cand
from utils.cer_statistics import unit_rows


class CandidateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(704)
        self.pool = ConceptPool()
        terms = [(c, f"kind-{c}", f"texture {c*18+j}")
                 for c in range(4) for j in range(18)]
        self.text = unit_rows(rng.normal(size=(72, 9)))
        cand.add_words(self.pool, 0, terms[:36], self.text[:36])
        self.old = unit_rows(rng.normal(size=(2, 9))) * .8
        x0 = unit_rows(rng.normal(size=(16, 9)))
        y0 = np.repeat([0, 1], 8)
        u, w, active = cand.extend(self.pool, np.arange(36), x0, y0,
                                   np.empty((0, 9)), None)
        self.assertFalse(w.any())
        self.previous = dict(U=unit_rows(u + rng.normal(scale=.1, size=u.shape)),
                             W=rng.normal(size=w.shape), active=active)
        cand.add_words(self.pool, 1, terms[36:], self.text[36:])
        self.allowed = cand.eligible(self.pool, [f"kind-{c}" for c in range(4)])
        self.x = unit_rows(rng.normal(size=(67, 9)))
        self.y = np.repeat([2, 3], [29, 38])
        self.u, self.w, self.ids = cand.extend(
            self.pool, self.allowed, self.x, self.y, self.old, self.previous)
        self.w_fit = rng.normal(scale=.2, size=self.w.shape)

    def specs(self, seed=301):
        return cand.propose_common(self.u, self.w_fit, self.ids, self.pool, self.allowed,
                                   20, self.x, self.y, 2, seed)

    def test_canonical_words_sources_and_visible_names_only(self):
        pool = ConceptPool()
        t0 = [(0, "red fox", s) for s in
              [" Short   fur ", "short FUR", "RED_fox tail", "red foxes", "swift tuna", "smell"]]
        cand.add_words(pool, 0, t0, self.text[:len(t0)])
        self.assertEqual(len(pool.records), 5)
        self.assertEqual(len(pool.records[0]["sources"]), 2)
        np.testing.assert_allclose(pool.axes[0], self.text[0])
        np.testing.assert_array_equal(cand.eligible(pool, ["red fox"]), [0, 2, 3])
        cand.add_words(pool, 1, [(1, "tuna", "SHORT fur")], self.text[6:7])
        np.testing.assert_array_equal(cand.eligible(pool, ["red fox", "tuna"]), [0, 2])
        self.assertEqual(pool.records[0]["born"], 0)
        np.testing.assert_allclose(pool.axes[0], self.text[0])
        with self.assertRaises(ValueError):
            cand.add_words(pool, 1, t0, self.text[:1])

    def test_all_rows_extend_and_old_weights_survive(self):
        self.assertEqual(self.w.shape, (4, 40))
        self.assertEqual(len(set(self.ids)), 40)
        np.testing.assert_array_equal(self.ids[:20], self.previous["active"])
        np.testing.assert_array_equal(self.u[:20], self.previous["U"])
        np.testing.assert_array_equal(self.w[:2, :20], self.previous["W"])
        np.testing.assert_allclose(self.u[20:], self.text[self.ids[20:]])
        self.assertFalse(self.w[2:].any())
        self.assertFalse(self.w[:, 20:].any())
        with self.assertRaises(ValueError):
            cand.extend(self.pool, self.ids[:-1], self.x, self.y, self.old, self.previous)
        with self.assertRaises(ValueError):
            cand.extend(self.pool, self.allowed, self.x, self.y+1, self.old, self.previous)

    def test_removed_column_score_equals_class_weighted_finite_difference(self):
        slot = 23
        text = self.text[:6]
        score = cand.sparse_scores(self.u, self.w_fit, slot, text, self.x, self.y, 2)
        base = self.w_fit @ self.u - np.outer(self.w_fit[:, slot], self.u[slot])

        def loss(matrix):
            logits = self.x @ matrix.T
            ce = logsumexp(logits, axis=1) - logits[np.arange(len(self.y)), self.y]
            return (ce[self.y == 2].mean() + ce[self.y == 3].mean()) / 4

        expected = []
        for axis in text:
            g = []
            for row in np.eye(4):
                change = np.outer(row, axis) * 1e-5
                g.append((loss(base + change) - loss(base - change)) / 2e-5)
            expected.append(np.linalg.norm(np.maximum(np.abs(g)-.00099, 0.)))
        np.testing.assert_allclose(score, expected, atol=1e-10, rtol=1e-8)
        with self.assertRaises(ValueError):
            cand.sparse_scores(self.u, self.w_fit, slot, text, self.x, self.y-1, 2)

    def test_rewire_exact_span_and_missing_dimension(self):
        u = np.vstack([np.eye(3), [1., 0., 0.]])
        w = np.arange(8, dtype=float).reshape(2, 4)
        a, b, meta = cand.rewire(u, w, 3)
        np.testing.assert_allclose(b @ a, w @ u)
        self.assertAlmostEqual(meta["residual"], 0.)
        self.assertAlmostEqual(meta["connection_cost"], abs(w[:, 3]).sum())
        a, b, meta = cand.rewire(u, w, 2)
        np.testing.assert_allclose(w @ u - b @ a, np.outer(w[:, 2], u[2]), atol=1e-12)
        self.assertAlmostEqual(meta["residual"], 1.)

    def test_proposals_are_seeded_unoccupied_and_scoped_to_current_slots(self):
        specs = self.specs()
        self.assertEqual(specs, self.specs())
        self.assertNotEqual(specs, self.specs(302))
        self.assertEqual(len({s["key"] for s in specs}), 13)
        self.assertEqual(specs[0]["kind"], "keep")
        for pos in (0, 1):
            swaps = [s for s in specs if s["kind"] == "swap" and s["position"] == pos]
            self.assertEqual(sorted(s["proposal"] for s in swaps), ["gradient"]*2 + ["random"]*2)
            self.assertEqual(len({s["word"] for s in swaps}), 4)
            self.assertTrue(all(s["word"] not in self.ids and s["word"] in self.allowed
                                and s["slot"] >= 20 for s in swaps))
        self.assertEqual(len({s["slot"] for s in specs[1:]}), 2)
        with self.assertRaises(ValueError):
            cand.propose_common(self.u, self.w, self.ids, self.pool, self.ids, 20,
                                self.x, self.y, 2, 301)

    def test_same_id_reset_distinct_from_swap_and_no_in_place_update(self):
        j = 28
        u = self.u.copy()
        u[j] *= -1
        reset = dict(kind="reset", slot=j)
        a, b, ids, _ = cand.trial_start(u, self.w_fit, self.ids, self.text, reset)
        np.testing.assert_array_equal(ids, self.ids)
        np.testing.assert_allclose(a[j], self.text[ids[j]])
        self.assertFalse(b[:, j].any())
        self.assertTrue(self.w_fit[:, j].any())
        self.assertLess(float(u[j] @ a[j]), -.99)
        for existing in (self.ids[j], self.ids[0], -1, len(self.text)):
            with self.assertRaises(ValueError):
                cand.trial_start(u, self.w_fit, self.ids, self.text,
                                 dict(kind="swap", slot=j, word=existing))
        for bad_slot in (-1, len(self.ids)):
            with self.assertRaises(ValueError):
                cand.trial_start(u, self.w_fit, self.ids, self.text,
                                 dict(kind="reset", slot=bad_slot))
        with self.assertRaises(ValueError):
            list(cand.refit_equal(u, self.w_fit, self.ids, self.text, dict(kind="reset", slot=4),
                                  20, self.x, self.y, self.old, 777, False))

    def test_random_words_independent_of_score_and_gradient_top_among_remaining(self):
        free = np.setdiff1d(self.allowed, self.ids)
        scores = np.arange(len(free), dtype=float)
        with patch.object(cand, "sparse_scores", return_value=scores):
            ascending = self.specs()
        with patch.object(cand, "sparse_scores", return_value=-scores):
            descending = self.specs()
        for pos in (0, 1):
            def words(specs, method):
                return [s["word"] for s in specs if s["kind"] == "swap"
                        and s["position"] == pos and s["proposal"] == method]

            chosen = words(ascending, "random")
            self.assertEqual(chosen, words(descending, "random"))
            other = np.setdiff1d(free, chosen)
            self.assertEqual(words(ascending, "gradient"), other[::-1][:2].tolist())
            self.assertEqual(words(descending, "gradient"), other[:2].tolist())

    def test_guard_uses_original_class_id_tie_breaks(self):
        x = np.eye(3)
        w = np.zeros((4, 3))
        y = np.array([2, 3, 3])
        new_wins = cand.current_guard(x, w, x, y, [91, 44, 83, 3], 2)
        old_wins = cand.current_guard(x, w, x, y, [1, 44, 83, 3], 2)
        self.assertEqual(new_wins, dict(correct=2, no=0, within=2, n=3))
        self.assertEqual(old_wins, dict(correct=0, no=3, within=2, n=3))
        self.assertTrue(cand.passes(new_wins, old_wins))
        self.assertFalse(cand.passes(old_wins, new_wins))
        self.assertFalse(cand.passes(dict(new_wins, within=1), new_wins))

    def test_five_epoch_prefix_is_identical_for_all_controls(self):
        for spec in self.specs()[:5]:
            args = (self.u, self.w_fit, self.ids, self.text, spec, 20,
                    self.x, self.y, self.old, 777)
            short = list(cand.refit_equal(*args, False))
            long = list(cand.refit_equal(*args, True))
            self.assertEqual([p[0] for p in short], [5])
            self.assertEqual([p[0] for p in long], [5, 20])
            for a, b in zip(short[0][1:4], long[0][1:4]):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(short[0][4], long[0][4])
            self.assertEqual(long[-1][4]["head_steps"], 40)
            self.assertEqual(long[-1][4]["cbl_steps"], 38)

    def test_rank_diagnostic_actual_feature_width(self):
        with threadpool_limits(limits=1):
            eye = np.eye(512)
            for count in (500, 550, 750, 1000):
                matrix = eye[np.arange(count) % 512]
                report = cand.rank_audit(matrix)
                self.assertEqual(report["rank"], min(count, 512))
                self.assertEqual(report["spans"], count >= 512)
                self.assertEqual(report["effective"], report["rank"])
                # Unit columns with one missing dimension, then a tiny independent entry.
                last = min(count, 512) - 1
                matrix[last] = eye[0]
                self.assertEqual(cand.rank_audit(matrix)["rank"], last)
                matrix[last] = unit_rows([eye[0] + 1e-7 * eye[last]])[0]
                ill = cand.rank_audit(matrix)
                self.assertEqual(ill["rank"], last + 1)
                self.assertEqual(ill["effective"], last)
