"""Synthetic P0/P1A checks. No original image, real CLIP weights or downloads."""
import gc
import json
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import weakref

import numpy as np

import run_cer_e0 as runner
from models.cer_e0 import (BIRTH, FULL, LEARN, INC, FROZEN, ConceptPool, carry, fit_head,
                           fit_phase, learn_t0, learn_active, matched_head, extend_axes,
                           MappingObjective)
from utils import cer_metrics as metrics
from utils.cer_statistics import (Moments, center_margins, rank_concepts,
                                  relative_risk, ridge, unit_rows)
from utils.cer_stream import (LocalCLIP, TASK_SIZES, _local_train, build_dev_split,
                              task_terms)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-8)


def synthetic():
    rng = np.random.RandomState(21)
    y = np.repeat([7, 2, 9, 4], [6, 10, 8, 13])
    x = unit_rows(rng.randn(len(y), 9))
    e = unit_rows(rng.randn(78, 9))
    weights = np.array([1 / (4 * (y == lab).sum()) for lab in y])
    return x, y, e, weights


class MathTests(unittest.TestCase):
    def setUp(self):
        self.x, self.y, self.e, self.p = synthetic()
        self.stats = Moments.from_task(self.x, self.y, (7, 2, 9, 4))

    def test_streamed_class_balanced_fp64(self):
        m = np.isin(self.y, [7, 2])
        old = Moments.from_task(self.x[m], self.y[m], (7, 2))
        new = Moments.from_task(self.x[~m], self.y[~m], (9, 4))
        merged = old.merge(new)
        close(merged.second, self.stats.second)
        close(merged.means, self.stats.means)
        close(merged.counts, [6, 10, 8, 13])
        close(merged.mean, self.p @ self.x)
        close(merged.second, (self.x.T * self.p) @ self.x)
        self.assertEqual(merged.second.dtype, np.float64)
        self.assertEqual(Moments.from_task(self.x.astype('f'), self.y, merged.classes).means.dtype,
                         np.float64)
        with self.assertRaises(ValueError):
            old.merge(old)
        with self.assertRaises(ValueError):
            Moments.from_task(self.x, self.y, (7, 2, 9))

    def test_late_projection_scatter_and_change(self):
        s = self.stats
        z = self.x @ self.e.T
        mu, second = s.project(self.e)
        close(mu, np.stack([z[self.y == c].mean(0) for c in s.classes]))
        close(second, (z.T * self.p) @ z)
        dx = np.stack([x - s.means[s.classes.index(c)] for x, c in zip(self.x, self.y)])
        close(s.within, (dx.T * self.p) @ dx)
        a = np.arange(10)
        close(a @ s.augmented @ a, self.p @ ((self.x @ a[:-1] + a[-1]) ** 2))

    def test_ridge_against_direct_and_svd_rank_deficient(self):
        for e in (self.e[:5], self.e, np.vstack([self.e, self.e[:7]])):
            w, b, info = ridge(self.stats, e, range(4))
            wt, bt, thin = ridge(self.stats, e, range(4), thin=True)
            close(w, wt)
            close(b, bt)
            close(info["df_excluding_intercept"], thin["df_excluding_intercept"])
            z = self.x @ e.T / np.sqrt(len(e))
            z = np.column_stack([z, np.ones(len(z))])
            target = self.y[:, None] == self.stats.classes
            reg = np.diag([info["lambda"]] * len(e) + [0.])
            solution = np.linalg.solve((z.T * self.p) @ z + reg, (z.T * self.p) @ target)
            close(z @ solution, self.x @ e.T @ w.T + b)
            close(w * np.sqrt(len(e)), solution[:-1].T)
            close(b, solution[-1])

    def test_wide_512_dimensional_synthetic_tied_directions(self):
        rng = np.random.RandomState(1993)
        x = unit_rows(rng.randn(60, 512))
        y = np.repeat([1, 2, 3], 20)
        e = unit_rows(rng.randn(525, 512))
        e[-1] = e[0] + 1e-14 * e[1]
        s = Moments.from_task(x, y, (1, 2, 3))
        w, b, _ = ridge(s, e, range(3))
        wt, bt, _ = ridge(s, e, range(3), thin=True)
        close(w, wt)
        close(b, bt)
        close((x @ e.T @ wt.T + bt).sum(1), 1.)

    def test_degenerate_inputs_rejected(self):
        with self.assertRaises(ValueError):
            unit_rows(np.zeros((1, 9)))
        with self.assertRaises(ValueError):
            rank_concepts(self.stats, np.zeros_like(self.e), (2,))
        with self.assertRaises(ValueError):
            ridge(self.stats, np.zeros_like(self.e), [0])
        with self.assertRaises(ValueError):
            ridge(self.stats, self.e, [0], relative=0.)

    def test_relative_risk_shared_and_different_supports(self):
        for same in (True, False):
            sets = ((0, 1, 2),) * 4 if same else ((0,), (1,), (5, 7), (3, 6, 9))
            h = fit_head(self.stats, self.e, sets)
            r = metrics.risk_audit(self.stats, h, self.e)
            scores = h.scores(self.x @ self.e.T)
            err = scores - (self.y[:, None] == self.stats.classes)
            centered = err - err.mean(1, keepdims=True)
            close(r["unpenalized_squared"], self.p @ (err ** 2).sum(1))
            close(r["relative_squared"], self.p @ (centered ** 2).sum(1))
            close(r["common_score_energy"], self.p @ (scores.sum(1) - 1) ** 2 / 4)
            self.assertEqual(r["equal_within_tol"], same)
            actual = self.p @ (metrics.winner(scores, h.classes) != self.y)
            self.assertLessEqual(actual, r["error_bound"] + 1e-10)

    def test_risk_with_new_competitors_and_common_shift(self):
        a = self.e[:5]
        b = np.linspace(-1., 1., 5)
        cls = self.stats.classes + (12,)
        r = relative_risk(self.stats, cls, a, b)
        r2 = relative_risk(self.stats, cls, a + self.e[8], b + .6)
        res = self.x @ a.T + b - (self.y[:, None] == cls)
        close(r["relative_squared"], self.p @ np.sum((res - res.mean(1, keepdims=True)) ** 2, 1))
        close(r["relative_squared"], r2["relative_squared"])
        self.assertFalse(r["bound_nontrivial"])
        self.assertNotAlmostEqual(r["common_score_energy"], r2["common_score_energy"])
        self.assertEqual(len(center_margins(self.stats, cls, a, b)), 8)

    def test_bound_nontrivial_exact_separation(self):
        s = Moments.from_task(np.eye(3), np.arange(3), (0, 1, 2))
        r = relative_risk(s, s.classes, np.eye(3), np.zeros(3))
        self.assertTrue(r["bound_nontrivial"])
        close(r["error_bound"], 0.)

    def test_full_birth_and_nested_semantic_heads(self):
        n = 16
        old = Moments.from_task(self.x[:n], self.y[:n], (7, 2))
        heads, _ = fit_phase(old, self.e[:70], {}, old.classes)
        self.assertIs(heads[FULL], heads[BIRTH])
        later, _ = fit_phase(self.stats, self.e, heads, (9, 4))
        self.assertEqual(len(later[BIRTH].support[0]), 70)
        self.assertEqual(len(later[FULL].support[0]), 78)
        for i in range(4):
            full = later["E0-64"].support[i]
            self.assertEqual(len(full), 64)
            for k in (16, 32, 64):
                h = later[f"E0-{k}"]
                self.assertEqual(h.support[i], full[:k])
                if i < 2:
                    self.assertEqual(h.support[i], heads[f"E0-{k}"].support[i])
                absent = np.ones(len(self.e), bool)
                absent[list(h.support[i])] = False
                self.assertTrue((h.weight[i, absent] == 0).all())

    def test_only_semantic_path_and_intervention(self):
        h = fit_head(self.stats, self.e, ((0, 2),) * 4)
        z = self.x @ self.e.T
        logits = h.scores(z)
        close(h.scores(np.zeros_like(z)), np.tile(h.bias, (len(z), 1)))
        changed = z.copy()
        changed[:, 2] = 0
        close(logits - h.scores(changed), z[:, 2, None] * h.weight[:, 2])
        self.assertGreater(np.max(abs(logits - h.scores(changed))), .001)
        with self.assertRaises(ValueError):
            h.scores(self.x)

    def test_carry_old_and_new_scores(self):
        m = self.y != 4
        old = Moments.from_task(self.x[m], self.y[m], (7, 2, 9))
        h0 = fit_head(old, self.e[:8], ((0, 2, 5),) * 3)
        h1 = fit_head(self.stats, self.e, ((1, 8, 15),) * 4)
        mix = carry(h0, h1)
        z = self.x @ self.e.T
        close(mix.scores(z)[:, :3], h0.scores(z[:, :8]))
        close(mix.scores(z)[:, 3], h1.scores(z)[:, 3])

    def test_t0_matched_at_initialization_and_after_adaptation(self):
        h = fit_phase(self.stats, self.e, {}, self.stats.classes)[0]["E0-32"]
        raw = self.e.copy()
        init, e0, audit = learn_t0(self.x, self.stats, self.e, h, steps=0)
        close(init.weight, h.weight)
        close(init.bias, h.bias)
        close(e0, self.e)
        close(audit["train_alignment"], 1.)
        learned, e1, audit = learn_t0(self.x, self.stats, self.e, h, steps=2)
        self.assertEqual(learned.support, h.support)
        close([x["lambda"] for x in learned.fit], [x["lambda"] for x in h.fit])
        close(self.e, raw)
        close(np.linalg.norm(e1, axis=1), 1.)
        self.assertGreater(max(audit["angle_degrees"]), 0.)
        self.assertTrue(np.isfinite(audit["train_alignment"]).all())
        self.assertEqual(len(audit["steps"]), 2)

    def test_response_correlation_matches_explicit(self):
        ids = np.arange(78)
        diag = metrics.RepresentationAudit(self.stats, self.e).geometry(ids)
        z = self.x @ self.e.T
        cov = np.cov(z.T, aweights=self.p)
        corr = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        close(diag["offdiag_rms_correlation"],
              np.mean(corr[~np.eye(len(corr), dtype=bool)] ** 2) ** .5)
        self.assertEqual(diag["direction_rank"], 9)


class MetricTests(unittest.TestCase):
    def test_four_errors_ties_and_recoverability(self):
        cls = (9, 2, 6, 4)
        y = np.array([9, 2, 6, 4, 4, 2])
        z = np.array([[0, 1, 0, 0], [1, 2, 4, 1], [3, 2, 1, 0],
                      [0, 0, 2, 1], [0, 0, 1, 1], [1, 1, 1, 1.]])
        rec, report = metrics.predictions(np.arange(len(y)), y, cls, z, 2)
        self.assertEqual(report["errors"], dict(OO=1, ON=1, NO=1, NN=1))
        self.assertEqual(sum(report["errors"].values()), len(y) - report["correct"])
        self.assertEqual(rec["blocking_count"][2], 2)
        self.assertEqual(rec["pred_class"][-1], 2)
        close(report["new"]["recoverable_pp"], 100 / 3)
        z[2, 0] = 0
        rec2, _ = metrics.predictions(np.arange(len(y)), y, cls, z, 2)
        self.assertEqual(metrics.paired(rec, rec2)["net"], 0)
        self.assertEqual(rec2["blocking_count"][2], 1)

    def test_paired_and_unpaired(self):
        y = np.array([2, 1, 2, 1])
        a = {"sample_id": np.arange(4), "true_class": y, "pred_class": np.array([1, 1, 1, 1])}
        b = dict(a, pred_class=np.array([2, 1, 2, 2]))
        p = metrics.paired(a, b)
        self.assertEqual((p["rescued"], p["damaged"], p["net"]), (2, 1, 1))
        close(p["delta_pp"], 25.)
        with self.assertRaises(ValueError):
            metrics.paired(a, dict(b, sample_id=np.arange(4)[::-1]))

    def test_scale_logit_weight_bias_and_margin(self):
        x, y, e, _ = synthetic()
        s = Moments.from_task(x, y, (7, 2, 9, 4))
        h = fit_head(s, e, ((0, 2, 7),) * 4)
        z = h.scores(x @ e.T)
        diag = metrics.scale_audit(h, z, y, (7, 2))
        close(diag["old"]["score_on_new"]["mean"], z[16:, :2].mean())
        close(diag["new"]["score_on_old"]["std"], z[:16, 2:].std())
        close(diag["old"]["bias"]["mean"], h.bias[:2].mean())
        close(diag["new"]["weight_l2"]["std"], np.linalg.norm(h.weight[2:], axis=1).std())
        margins = [z[i, h.classes.index(c)] - max(np.delete(z[i], h.classes.index(c)))
                   for i, c in enumerate(y[:16])]
        close(diag["true_margin_old"]["mean"], np.mean(margins))

    def test_forgetting_is_not_positive_backward_transfer(self):
        a = [[70.], [80., 74.], [76., 70., 80.]]
        b = [[70.], [65., 74.], [69., 72., 80.]]
        result = metrics.trajectory([{"all": i, "birth_candidates": j} for i, j in zip(a, b)])
        t = result["all"]["stages"][-1]
        self.assertTrue(t["strictly_positive_bwt"])
        self.assertEqual(t["bwt_pp"], 1.)
        self.assertEqual(t["forgetting_pp"], 4.)
        self.assertFalse(result["birth_candidates"]["stages"][-1]["strictly_positive_bwt"])


class ProtocolTests(unittest.TestCase):
    def test_split_official_order_and_dev_disjoint(self):
        split = build_dev_split(np.repeat(np.arange(100), 500))
        close(sum(split.tasks, ()), np.random.RandomState(1993).permutation(100)[:50])
        self.assertEqual(tuple(map(len, split.tasks)), TASK_SIZES)
        train = np.concatenate([split.indices(t, False) for t in range(5)])
        dev = split.indices(4, True)
        self.assertEqual((len(train), len(dev)), (20000, 5000))
        self.assertFalse(set(train).intersection(dev))
        self.assertEqual(len(np.unique(train)), 20000)
        for t in range(5):
            self.assertEqual(len(split.indices(t, True)), 3000 + 500 * t)
        with self.assertRaises(IndexError):
            split.indices(5, False)

    def test_no_official_test_file_access_or_download(self):
        from torchvision.datasets import CIFAR100
        from unittest.mock import mock_open
        fake = {"data": np.zeros((1, 3072), dtype="uint8"), "fine_labels": [1]}
        with patch("torchvision.datasets.utils.check_integrity", return_value=True) as check, \
                patch.object(CIFAR100, "download", side_effect=AssertionError), \
                patch("builtins.open", mock_open()) as files, patch("pickle.load", return_value=fake):
            data = _local_train("dummy")
            self.assertEqual(data.targets, [1])
            self.assertEqual([Path(x.args[0]).name for x in check.call_args_list], ["train"])
            self.assertEqual([Path(x.args[0]).name for x in files.call_args_list], ["train"])

    def test_arrival_only_and_no_future_normalization(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / "concepts.json").write_text(json.dumps({"7": [" Feather ", "feather"],
                                                          "3": ["future"]}))
            (root / "cifar_label2class.json").write_text(json.dumps({"7": "bird", "3": "bug"}))
            terms = task_terms(root, (7,))
            pool = ConceptPool()
            seen = []
            def encode(words):
                seen.extend(words)
                return np.eye(3)[:len(words)]
            pool.extend(0, terms, encode)
            self.assertEqual(seen, ["Feather"])
            self.assertNotIn("future", str(pool.records))
            pool.extend(1, task_terms(root, (3,)), encode)
            self.assertEqual(seen, ["Feather", "future"])

    def test_no_weight_download(self):
        with self.assertRaises(FileNotFoundError):
            LocalCLIP("does_not_exist_1234.pt", "cpu", 8)

    def test_local_clip_adapter_freezes_and_normalizes(self):
        import torch
        from unittest.mock import Mock
        class FakeCLIP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.param = torch.nn.Parameter(torch.ones(512))
                self.visual = SimpleNamespace(output_dim=512, input_resolution=224,
                                              conv1=SimpleNamespace(kernel_size=(16, 16),
                                                                    out_channels=768))

            def encode_image(self, x):
                return self.param.expand(len(x), -1)

            encode_text = encode_image

        model = FakeCLIP()
        clip = SimpleNamespace(load=Mock(return_value=(model, None)),
                               tokenize=Mock(side_effect=lambda words: torch.arange(len(words))))
        with tempfile.TemporaryDirectory() as tmp, patch.dict("sys.modules", {"clip": clip}):
            file = Path(tmp) / "mock-clip.pt"
            file.touch()
            adapter = LocalCLIP(file, "cpu", 2)
            clip.load.assert_called_once_with(str(file.resolve()), device="cpu", jit=False)
            self.assertFalse(model.training)
            self.assertFalse(model.param.requires_grad)
            from utils.cer_resources import PhaseResources
            with PhaseResources("cpu") as phase:
                embeddings = adapter.images(torch.zeros(3, 3))
                z = adapter.text(["red", "blue", "tree"])
            self.assertEqual(embeddings.dtype, np.float64)
            self.assertEqual(z.dtype, np.float64)
            self.assertEqual(phase.report()["calls"], {"image_encoder": 1, "text_encoder": 2})
            self.assertEqual(phase.report()["transfer_bytes"], {})
            close(np.linalg.norm(embeddings, axis=1), 1.)
            self.assertEqual(z.shape, (3, 512))
            self.assertEqual(clip.tokenize.call_count, 2)
            close(np.linalg.norm(z, axis=1), 1.)


def gradient_check():
    """Compare the actual PyTorch gradient to an independent direct data fit.

    Use unequal class populations and a nonstationary direction so both the
    ridge and the alignment derivatives are nonzero. Exclude old samples
    from the alignment term but include them in the supervised fit.
    """
    import torch

    x, y, e, p = synthetic()
    axes = e[:9]
    stats = Moments.from_task(x, y, (7, 2, 9, 4))
    supports = ((1, 0), (2, 4), (0, 6, 7), (6, 3))
    ref = fit_head(stats, axes, supports)
    active = np.array([6, 7])
    problem = MappingObjective(x[16:], stats, axes, ref, active, "cpu")
    trial = axes[active] + .023 * e[9:11]
    raw = torch.tensor(trial, requires_grad=True)
    info = problem.backward(raw)
    analytic = raw.grad.numpy().copy()

    def value(u):
        w = axes.copy()
        w[active] = unit_rows(u)
        loss = 0.
        for row in (2, 3):
            z = x @ w[list(supports[row])].T
            z = np.column_stack((z, np.ones(len(x))))
            target = (y == ref.classes[row]).astype(float)
            reg = ref.fit[row]["raw_penalty"]
            gram = (z.T * p) @ z
            gram[:-1, :-1] += reg * np.eye(z.shape[1]-1)
            coef = np.linalg.solve(gram, z.T @ (p * target))
            loss += p @ ((z @ coef - target) ** 2) + reg * (coef[:-1] @ coef[:-1])
        a = (x[16:] @ w[active].T) ** 3
        b = (x[16:] @ axes[active].T) ** 3
        alignment = ((a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0))).mean()
        return loss + 1 - alignment

    numeric = np.empty_like(trial)
    eps = 1e-6
    for index in np.ndindex(trial.shape):
        perturb = np.zeros_like(trial)
        perturb[index] = eps
        numeric[index] = (value(trial + perturb) - value(trial - perturb)) / (2 * eps)
    return {"max_abs": float(abs(analytic-numeric).max()),
            "relative_l2": float(np.linalg.norm(analytic-numeric) / np.linalg.norm(numeric)),
            "value_abs": abs(float(value(trial)) - (info["ridge"] + 1 - info["alignment"])),
            "grad_cls": info["grad_cls_l2"], "grad_align": info["grad_align_l2"]}


class MappingTests(unittest.TestCase):
    def test_envelope_and_cubic_gradient_central_difference(self):
        errors = gradient_check()
        self.assertLess(errors["value_abs"], 1e-10)
        self.assertLess(errors["relative_l2"], 1e-7)
        self.assertLess(errors["max_abs"], 1e-8)
        self.assertGreater(min(errors["grad_cls"], errors["grad_align"]), 1e-4)

    def test_first_appearance_shared_rows_inactive_rows_and_old_mse(self):
        x, y, e, _ = synthetic()
        old = Moments.from_task(x[:16], y[:16], (7, 2))
        all_stats = old.merge(Moments.from_task(x[16:], y[16:], (9, 4)))
        original = e[:10].copy()
        initial = extend_axes(e[11:17], original)
        prior = initial.copy()
        h = fit_head(all_stats, original, ((1, 2), (3, 4), (0, 5, 6), (0, 6, 8)))
        after, learned, audit = learn_active(x[16:], all_stats, initial, h, old, 6, steps=3)
        self.assertEqual(audit["concept_ids"], [6, 8])
        self.assertEqual(audit["shared_active_new_count"], 1)
        self.assertEqual(audit["reused_old_concept_count"], 2)
        self.assertEqual(audit["per_new_class"]["9"]["learnable"], 1)
        np.testing.assert_array_equal(learned[:6], prior[:6])
        np.testing.assert_array_equal(learned[[7,9]], original[[7,9]])
        np.testing.assert_array_equal(initial, prior)
        np.testing.assert_array_equal(original, e[:10])
        self.assertGreater(np.linalg.norm(learned[6]-original[6]), 0)
        delta = x[:16] @ (learned[[6,8]] - original[[6,8]]).T
        close(audit["old_response_mse"], .5 * ((delta[:6]**2).mean(0) + (delta[6:]**2).mean(0)))
        close(audit["old_mean_change"], np.stack([delta[:6].mean(0), delta[6:].mean(0)]))
        direct = np.stack([(x[y == c] @ learned.T).mean(0) for c in old.classes])
        close(old.project(learned)[0], direct)
        before = matched_head(all_stats, initial, h)
        np.testing.assert_array_equal(after.weight[:2], before.weight[:2])
        np.testing.assert_array_equal(after.bias[:2], before.bias[:2])

    def test_zero_active_skip_optimizer_and_keep_state(self):
        x, y, e, _ = synthetic()
        old = Moments.from_task(x[:16], y[:16], (7, 2))
        all_stats = Moments.from_task(x, y, (7, 2, 9, 4))
        h = fit_head(all_stats, e, ((0, 1), (1, 2), (2, 3), (0, 3)))
        with patch("torch.optim.Adam", side_effect=AssertionError):
            for first in (4, len(e)):
                head, m, audit = learn_active(x[16:], all_stats, e, h, old, first)
                np.testing.assert_array_equal(m, e)
                np.testing.assert_array_equal(head.weight, h.weight)
                self.assertEqual(audit["steps"], [])
                self.assertTrue(audit["skipped_no_active"])
                self.assertEqual(audit["trained_count"], 0)

    def test_t0_shared_values_independent_maps_and_untouched_pool(self):
        x, y, e, _ = synthetic()
        stats = Moments.from_task(x, y, (7, 2, 9, 4))
        heads, _ = fit_phase(stats, e, {}, stats.classes)
        original = e.copy()
        ref = heads["E0-32"].weight.copy()
        maps, _, _ = runner._fit_mappings(0, x, stats, None, {}, heads, e, 2, "cpu")
        for i, name in enumerate((LEARN, FROZEN, INC)):
            self.assertFalse(np.shares_memory(maps[name], e))
            for previous in (LEARN, FROZEN, INC)[:i]:
                self.assertFalse(np.shares_memory(maps[name], maps[previous]))
        np.testing.assert_array_equal(e, original)
        np.testing.assert_array_equal(heads["E0-32"].weight, ref)

    def test_access_weight_and_net_are_different(self):
        x, y, e, _ = synthetic()
        stats = Moments.from_task(x, y, (7, 2, 9, 4))
        h = fit_head(stats, e[:4], ((0, 1, 2, 3),)*4)
        h.weight[:2, 2:] = 0.
        recs = [{"born": j//2} for j in range(4)]
        info = metrics.concept_audit(h, recs, h.weight, abs(h.weight), 1, 2)
        close(info["new_terms_access_fraction"], 1.)
        close(info["new_terms_effective_weight_fraction"], 0.)
        close(info["late_contribution_fraction_on_old"], 0.)
        z = x @ e[:4].T
        scores = h.scores(z)
        rec, _ = metrics.predictions(np.arange(len(y)), y, h.classes, scores, 2)
        effects = metrics.evidence_batch(h, z, scores, y, np.arange(2,4), 2)
        audit = metrics.evidence_report(effects, rec, h.classes, 2)
        self.assertEqual(audit["mask_old_rows_to_intact_no_refit"]["all"]["net"], 0)
        for j, c in enumerate(y):
            row = h.classes.index(c)
            competitor = h.classes.index(effects["rival"][j])
            close(effects["true_signed"][j], z[j, 2:] @ h.weight[row, 2:])
            close(effects["rival_absolute"][j], abs(z[j, 2:]*h.weight[competitor, 2:]).sum())

    def test_aggregate_alignment_separates_old_new(self):
        x, y, e, _ = synthetic()
        old = np.isin(y, [7, 2])
        audit = metrics.AlignmentAudit([0, 2])
        z = x @ e.T
        changed = z.copy()
        changed[old] *= -1
        for ix in np.array_split(np.arange(len(x)), 5):
            audit.add(z[ix], changed[ix], old[ix])
        close(audit.finish()["dev_alignment_old"], -1.)
        close(audit.finish()["dev_alignment_new"], 1.)

    def test_t0_only_cli_trains_once_and_marks_partial(self):
        import sys
        stream = SyntheticStream()
        encoder = SyntheticEncoder(stream)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "partial"
            argv = ["run_cer_e0.py", "--data-root", tmp, "--checkpoint", "synthetic",
                    "--output", str(out), "--stop-after-task", "0"]
            with patch.object(sys, "argv", argv), patch.object(runner, "CifarDevStream",
                                                              return_value=stream), \
                    patch.object(runner, "LocalCLIP", return_value=encoder), \
                    patch.object(runner, "learn_t0", wraps=runner.learn_t0) as fit:
                runner.main()
                self.assertEqual(fit.call_count, 1)
            self.assertEqual(stream.calls, [(0, False), (0, True)])
            self.assertFalse((out/"T1").exists())
            self.assertEqual(json.loads((out/"completion.json").read_text())["status"], "partial")
            for item in json.loads((out/"summary.json").read_text()).values():
                self.assertTrue(item["partial_run"])
                self.assertEqual(set(item["summary"]), {"A_avg", "Last"})
            with self.assertRaises(ValueError):
                runner.run_stream(stream, encoder, out/"invalid", stop_after_task=5)

    def test_cuda_timing_synchronizes_and_cpu_reports_no_cuda(self):
        from utils.cer_resources import PhaseResources, measure
        with PhaseResources("cpu") as cpu:
            with measure("cpu_work"):
                pass
        self.assertIsNone(cpu.report()["cuda_peak_allocated_bytes"])
        with patch("torch.cuda.synchronize") as sync, \
                patch("torch.cuda.reset_peak_memory_stats") as reset, \
                patch("torch.cuda.max_memory_allocated", return_value=100), \
                patch("torch.cuda.max_memory_reserved", return_value=200):
            with PhaseResources("cuda:0") as gpu:
                with measure("transfer", gpu=True, transfer_bytes=64):
                    pass
            report = gpu.report()
            self.assertEqual(sync.call_count, 4)
            reset.assert_called_once_with("cuda:0")
            self.assertEqual(report["transfer_bytes"]["transfer"], 64)
            self.assertEqual(report["cuda_peak_reserved_bytes"], 200)


class SyntheticStream:
    """Original class order/counts, tiny populations. No data or checkpoint files."""
    def __init__(self):
        self.y = np.repeat(np.arange(100), 6)
        self.split = build_dev_split(self.y, n_train=4, n_dev=2)
        self.tasks = self.split.tasks
        self.phase = -1
        self.calls = []
        self.old_buffers = []

    def terms(self, t):
        gc.collect()
        if t != self.phase + 1 or any(ref() is not None for ref in self.old_buffers):
            raise AssertionError("phase order or retained per-image training cache")
        self.phase = t
        return [(c, f"class-{c}", f"attr-{c}-{i}") for c in self.tasks[t] for i in range(3)]

    def batches(self, t, evaluation):
        self.calls.append((t, evaluation))
        ids = self.split.indices(t, evaluation)
        for offset in range(0, len(ids), 37):
            batch = ids[offset:offset+37]
            yield batch, (batch, evaluation), self.y[batch]


class SyntheticEncoder:
    def __init__(self, stream):
        self.stream = stream
        self.train_ids = []
        self.dev_count = 0
        self.texts = []

    def text(self, words):
        for term in words:
            if int(term.split("-")[1]) not in self.stream.tasks[self.stream.phase]:
                raise AssertionError("future/old text was encoded")
        self.texts.extend(words)
        return np.random.RandomState(20 + self.stream.phase).normal(size=(len(words), 12))

    def images(self, batch):
        ids, evaluation = batch
        data = unit_rows(np.stack([np.random.RandomState(int(i)).randn(12) for i in ids]))
        if not evaluation:
            self.train_ids.extend(ids.tolist())
            self.stream.old_buffers.append(weakref.ref(data))
        else:
            self.dev_count += len(data)
        return data


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name) / "synthetic"
        cls.stream = SyntheticStream()
        cls.encoder = SyntheticEncoder(cls.stream)
        real_fetch = runner._train_features
        def audited_fetch(stream, encoder, t):
            x, y = real_fetch(stream, encoder, t)
            stream.old_buffers.extend((weakref.ref(x), weakref.ref(y)))
            return x, y
        with patch.object(runner, "_train_features", audited_fetch):
            cls.result = runner.run_stream(cls.stream, cls.encoder, cls.root)
        gc.collect()

    def read(self, name):
        return json.loads((self.root / name).read_text(encoding="utf-8"))

    def test_05_phases_one_pass_per_partition(self):
        ids = self.encoder.train_ids
        self.assertEqual(len(set(ids)), 200)
        self.assertEqual(len(ids), 200)
        self.assertEqual(self.encoder.dev_count, 400)
        self.assertEqual(len(set(self.encoder.texts)), 150)
        self.assertEqual(self.stream.calls, [(i, flag) for i in range(5) for flag in (False, True)])
        self.assertTrue(all(ref() is None for ref in self.stream.old_buffers))

    def test_all_heads_and_no_t0_probe_carry(self):
        self.assertEqual(set(self.result), {FULL, BIRTH, LEARN, INC, FROZEN, "E0-16", "E0-32", "E0-64"})
        self.assertEqual(len(self.result[LEARN]["per_task"]), 1)
        self.assertFalse((self.root / "T1" / LEARN).exists())
        audit = self.read("T0/mapping_probe.json")
        self.assertEqual(len(audit["steps"]), 20)
        self.assertEqual(len(audit["train_alignment"]), len(audit["dev_alignment"]))
        self.assertEqual(len(audit["angle_degrees"]), len(audit["concept_ids"]))
        base = self.read("T0/E0-32/support.json")
        adapted = self.read("T0/E0-Learn-T0/support.json")
        self.assertEqual(base["ids"], adapted["ids"])
        close([f["lambda"] for f in base["fits"]], [f["lambda"] for f in adapted["fits"]])
        with np.load(self.root / "T0" / FULL / "W0.npz") as a, \
                np.load(self.root / "T0" / BIRTH / "W0.npz") as b:
            close(a["scores"], b["scores"])

    def test_history_whitelist_and_visible_classes_only(self):
        for t in range(5):
            visible = sum(self.stream.tasks[:t+1], ())
            with np.load(self.root / f"T{t}/state.npz") as state:
                self.assertEqual(set(state.files), {"classes", "counts", "means", "second", "axes"})
                close(state["classes"], visible)
                self.assertEqual(state["means"].shape, (len(visible), 12))
                self.assertEqual(state["axes"].shape, (3 * len(visible), 12))
                self.assertEqual(state["second"].dtype, np.float64)
            terms = self.read(f"T{t}/concepts.json")
            self.assertEqual({s["class"] for r in terms for s in r["sources"]}, set(visible))
            self.assertTrue(all(r["born"] <= t for r in terms))
            self.assertEqual(len(self.read(f"T{t}/birth_ranking.json")), TASK_SIZES[t])

    def test_report_recomputes_and_uses_task_four(self):
        output = self.read("summary.json")
        for k in (FULL, BIRTH, "E0-16", "E0-32", "E0-64", INC, FROZEN):
            data = output[k]
            self.assertEqual(len(data["per_task"]), 5)
            self.assertIsNone(data["per_task"][0]["old"])
            self.assertIsNone(data["per_task"][0]["new"])
            result = data["summary"]
            self.assertEqual(set(result), {"Old", "New", "A_avg", "A_inc", "Last", "Old4", "New4"})
            acc = []
            for t in range(5):
                with np.load(self.root / f"T{t}" / k / "W0.npz") as p:
                    correct = p["true_class"] == p["pred_class"]
                    acc.append(100 * correct.mean())
                    self.assertEqual(sum(data["per_task"][t]["errors"].values()), (~correct).sum())
                    self.assertFalse(set(p["sample_id"]) & set(self.encoder.train_ids))
            close(result["A_avg"], np.mean(acc))
            close(result["A_inc"], np.mean(acc[1:]))
            close(result["Last"], acc[-1])
            for key in ("old", "new"):
                close(result[key.title()+"4"], data["per_task"][4][key]["accuracy"])
            for key in ("all", "birth_candidates"):
                self.assertEqual([len(r) for r in data["cohorts"][key]["matrix_percent"]], [1,2,3,4,5])
        self.assertEqual(output[BIRTH]["vs_full_birth"][-1]["less_forgetting_pp"], 0.)

    def test_state_comparison_and_paired_reproduction(self):
        base = self.root / "T4/E0-32"
        diag = self.read("T4/E0-32/diagnostics.json")
        states = diag["states"]
        self.assertEqual(set(states["scale"]), {"Wminus", "Wcarry", "W0"})
        self.assertIn("old", states["scale"]["Wminus"])
        self.assertIn("new", states["scale"]["Wcarry"])
        self.assertIn("true_margin_new", states["scale"]["W0"])
        self.assertIn("bound_nontrivial", states["old_train_proxy"]["W0_all"])
        self.assertGreaterEqual(diag["current_train_risk"]["slack"], -1e-8)
        with np.load(base / "Wminus_old.npz") as old, np.load(base / "Wcarry.npz") as car, \
                np.load(base / "W0.npz") as final:
            mask = np.isin(car["sample_id"], old["sample_id"])
            close(car["scores"][mask, :45], old["scores"])
            close(car["scores"][:, 45:], final["scores"][:, 45:])
            net = ((final["true_class"] == final["pred_class"])[mask].sum()
                   - (old["true_class"] == old["pred_class"]).sum())
            self.assertEqual(states["Wminus_to_W0_old"]["net"], net)
            self.assertEqual(states["Wminus_to_Wcarry_old"]["net"] +
                             states["Wcarry_to_W0_old"]["net"], net)
        paired = self.read("T4/paired.json")[BIRTH + "_to_" + FULL]["old"]
        close(paired["delta_pp"], self.result[FULL]["vs_full_birth"][-1]["relative_old_accuracy_pp"])

    def test_full_birth_diagnostics_separate_union_and_late_evidence(self):
        full = self.read("T4/E0-Full/diagnostics.json")
        birth = self.read("T4/E0-Full-Birth/diagnostics.json")
        self.assertEqual(full["representation"]["union"], birth["representation"]["union"])
        self.assertEqual(len(full["representation"]["by_support"]), 1)
        self.assertEqual(len(birth["representation"]["by_support"]), 5)
        self.assertEqual(birth["representation"]["by_support"][0]["support_union_size"], 90)
        close(birth["post_birth_absolute_contribution"], 0.)
        self.assertGreater(sum(full["post_birth_absolute_contribution"]), 0.)
        self.assertTrue(full["all_seen_train_risk"]["shared_support"])
        self.assertFalse(birth["all_seen_train_risk"]["shared_support"])
        with np.load(self.root / "T4/E0-Full/head.npz") as model, \
                np.load(self.root / "T4/E0-Full/W0.npz") as pred:
            expected = [np.mean(pred["true_score"][pred["true_class"] == c]) for c in model["classes"]]
            close(model["mean_signed"].sum(1) + model["bias"], expected)

    def test_exclusive_result_directory(self):
        with self.assertRaises(FileExistsError):
            runner.run_stream(self.stream, self.encoder, self.root)

    def axes(self, t, name):
        with np.load(self.root / f"T{t}/state.npz") as data:
            axes = data["axes"]
        with np.load(self.root / f"T{t}/{name}/mapping.npz") as delta:
            axes[delta["ids"]] = delta["directions"]
        return axes

    def test_repeated_terms_skip_adaptation_and_export_empty_ids(self):
        class NoArrival(SyntheticStream):
            def terms(self, t):
                rows = super().terms(t)
                if not t:
                    return rows
                first = self.tasks[0][0]
                return [(c, name, f"attr-{first}-0") for c, name, _ in rows]

        with tempfile.TemporaryDirectory() as tmp:
            stream = NoArrival()
            encoder = SyntheticEncoder(stream)
            out = Path(tmp) / "short"
            runner.run_stream(stream, encoder, out, stop_after_task=1)
            probe = json.loads((out / "T1/mapping_probe.json").read_text())
            self.assertEqual(len(encoder.texts), 90)
            self.assertTrue(probe["skipped_no_active"])
            self.assertEqual(probe["new_concept_count"], 0)
            self.assertEqual(probe["immediate"]["all"]["net"], 0)
            with np.load(out / "T1/mapping_updates.npz") as data:
                self.assertEqual(data[INC].shape, (0, 12))
            with np.load(out / "T1" / INC / "W0.npz") as a, np.load(out / "T1" / FROZEN / "W0.npz") as b:
                np.testing.assert_array_equal(a["scores"], b["scores"])
            with np.load(out / "T0" / INC / "W0.npz") as a, np.load(self.root / "T0" / INC / "W0.npz") as b:
                np.testing.assert_array_equal(a["scores"], b["scores"])

    def test_shared_t0_head_outputs_and_learned_directions(self):
        base = self.root / "T0"
        learned = np.load(base / "learned_axes.npy")
        for name in (INC, FROZEN):
            np.testing.assert_array_equal(self.axes(0, name), learned)
            for filename in ("head.npz", "W0.npz"):
                with np.load(base / LEARN / filename) as first, np.load(base / name / filename) as second:
                    for key in first.files:
                        np.testing.assert_array_equal(first[key], second[key])

    def test_all_32_support_and_raw_penalties_match(self):
        for t in range(5):
            ref = self.read(f"T{t}/E0-32/support.json")
            self.assertTrue(all(len(row) == 32 for row in ref["ids"]))
            for name in ([INC, FROZEN] if t else [INC, FROZEN, LEARN]):
                group = self.read(f"T{t}/{name}/support.json")
                self.assertEqual(ref["ids"], group["ids"])
                self.assertEqual([r["raw_penalty"] for r in ref["fits"]],
                                 [r["raw_penalty"] for r in group["fits"]])

    def test_only_selected_new_directions_change_and_history_is_frozen(self):
        old_width = 0
        for t in range(5):
            with np.load(self.root / f"T{t}/state.npz") as state:
                text = state["axes"]
            audit = self.read(f"T{t}/mapping_probe.json")
            supports = self.read(f"T{t}/E0-32/support.json")["ids"][-TASK_SIZES[t]:]
            active = sorted({i for support in supports for i in support if i >= old_width})
            self.assertEqual(audit["concept_ids"], active)
            self.assertEqual(audit["trained_count"], len(active))
            self.assertEqual(len(audit["steps"]), 20)
            self.assertEqual(len(audit["per_new_class"]), TASK_SIZES[t])
            for field in ("direction_cosine", "angle_degrees", "train_alignment", "dev_alignment_new"):
                self.assertEqual(len(audit[field]), len(active))
            if t:
                self.assertEqual(len(audit["dev_alignment_old"]), len(active))
                self.assertEqual(len(audit["old_response_mse"]), len(active))
            for name in (INC, FROZEN):
                a = self.axes(t, name)
                if t:
                    np.testing.assert_array_equal(a[:old_width], self.axes(t-1, name))
                frozen = sorted(set(range(old_width, len(text))) - set(active))
                np.testing.assert_array_equal(a[frozen], text[frozen])
                if t and name == FROZEN:
                    np.testing.assert_array_equal(a[old_width:], text[old_width:])
                else:
                    self.assertGreater(np.linalg.norm(a[active]-text[active]), 0)
            old_width = len(text)

    def test_previous_branch_scores_and_oo_labels(self):
        for t in range(1, 5):
            for name in (INC, FROZEN, "E0-32"):
                with np.load(self.root / f"T{t-1}/{name}/W0.npz") as prev, \
                        np.load(self.root / f"T{t}/{name}/Wminus_old.npz") as old:
                    np.testing.assert_array_equal(old["sample_id"], prev["sample_id"])
                    close(old["scores"], prev["scores"])
                    expected = np.where(old["true_class"] == old["pred_class"], "ok", "OO")
                    np.testing.assert_array_equal(old["error_type"], expected)
                    self.assertIn("OO", expected)
                states = self.read(f"T{t}/{name}/diagnostics.json")["states"]
                for key in ("Wminus", "Wcarry", "W0"):
                    scales = states["scale"][key]
                    self.assertIn("true_margin_old", scales)
                    for group in (["old"] if key == "Wminus" else ["old", "new"]):
                        for field in ("weight_l2", "bias", "score_on_old", "score_on_new"):
                            self.assertIn("std", scales[group][field])

    def test_before_update_old_scores_and_all_pairs_are_reproducible(self):
        for t in range(5):
            base = self.root / f"T{t}"
            pairs = self.read(f"T{t}/paired.json")
            probe = self.read(f"T{t}/mapping_probe.json")
            start = runner.BEFORE if t else "E0-32"
            self.assertEqual(pairs[start+"_to_"+INC], probe["immediate"])
            if t:
                n = sum(TASK_SIZES[:t])
                with np.load(base / INC / "before_update.npz") as a, np.load(base / INC / "W0.npz") as b:
                    np.testing.assert_array_equal(a["pred_old_only"], b["pred_old_only"])
                    np.testing.assert_array_equal(a["scores"][:, :n], b["scores"][:, :n])
            for key, values in pairs.items():
                left, right = key.split("_to_")
                before = (base / INC / "before_update.npz" if left == runner.BEFORE
                          else base / left / "W0.npz")
                with np.load(before) as a, np.load(base / right / "W0.npz") as b:
                    np.testing.assert_array_equal(a["sample_id"], b["sample_id"])
                    np.testing.assert_array_equal(a["true_class"], b["true_class"])
                    truth = a["true_class"]
                    old = np.isin(truth, sum(self.stream.tasks[:t], ()))
                    for group, stats in values.items():
                        mask = {"all": np.ones(len(old), bool), "old": old, "new": ~old}[group]
                        x = (a["pred_class"] == truth)[mask]
                        y = (b["pred_class"] == truth)[mask]
                        self.assertEqual(stats["net"], y.sum() - x.sum())
                        close(stats["delta_pp"], 100 * (y.mean() - x.mean()))

    def test_class_matrices_use_fixed_birth_candidates(self):
        x = self.result[INC]["class_matrices_percent"]
        labels = x["class_ids"]
        for t in range(5):
            with np.load(self.root / f"T{t}/{INC}/W0.npz") as rec:
                for born, cohort in enumerate(self.stream.tasks):
                    k = sum(TASK_SIZES[:born+1])
                    for c in cohort:
                        idx = labels.index(c)
                        if born > t:
                            self.assertIsNone(x["all"][t][idx])
                            self.assertIsNone(x["birth_candidates"][t][idx])
                            continue
                        mask = rec["true_class"] == c
                        pred = metrics.winner(rec["scores"][mask, :k], labels[:k])
                        close(x["birth_candidates"][t][idx], 100 * np.mean(pred == c))
                        close(x["all"][t][idx], 100 * np.mean(rec["pred_class"][mask] == c))

    def test_all_files_load_and_resource_scopes(self):
        self.assertEqual(self.read("completion.json")["status"], "complete")
        self.assertEqual(self.read("completion.json")["completed_tasks"], list(range(5)))
        for path in self.root.rglob("*.json"):
            json.loads(path.read_text(encoding="utf-8"), parse_constant=self.fail)
        for path in self.root.rglob("*.npz"):
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    value = data[key]
                    if value.dtype.kind == "f":
                        self.assertTrue(np.isfinite(value).all(), (path, key))
        for t in range(5):
            info = self.read(f"T{t}/resources.json")
            self.assertGreater(info["cpu_process_peak_rss_bytes"], 0)
            self.assertIsNone(info["cuda_peak_allocated_bytes"])
            self.assertEqual(info["calls"]["mapping_train_incremental" if t else "mapping_train_t0"], 1)
            for part in ("ridge_thin_svd", "ridge_system_solve", "diagnostic_svd", "moments",
                         "concept_ranking", "dev_classification", "train_images_and_loading"):
                self.assertGreater(info["inclusive_seconds"][part], 0)
            n = sum(TASK_SIZES[:t+1])
            self.assertEqual(info["dense_heads_bytes"][INC], n*(info["vocabulary"]+1)*8)
            self.assertEqual(info["theoretical_sparse_bytes"][INC], 16*n*32+8*(2*n+1))


class DeviceTests(unittest.TestCase):
    def check_error(self, device, available, message):
        import io
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            argv = ["runner", "--data-root", tmp, "--checkpoint", "fake",
                    "--output", str(out), "--device", device]
            with patch.object(sys, "argv", argv), patch.object(sys, "stderr", io.StringIO()) as err, \
                    patch("torch.cuda.is_available", return_value=available), \
                    patch("torch.cuda.device_count", return_value=2), \
                    patch.object(runner, "run_seed") as run:
                with self.assertRaises(SystemExit) as caught:
                    runner.main()
                self.assertEqual(caught.exception.code, 2)
                self.assertIn(message, err.getvalue())
                run.assert_not_called()
                self.assertFalse(out.exists())

    def test_cuda_unavailable(self):
        self.check_error("cuda:0", False, "CUDA is unavailable")

    def test_index_equal_to_count(self):
        self.check_error("cuda:2", True, "2 visible CUDA device(s)")

    def test_visible_logical_indices(self):
        import os
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4,7"}), \
                patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.device_count", return_value=2):
            for device in ("cuda", "cuda:0", "cuda:1"):
                runner.validate_device(device)
            with self.assertRaisesRegex(ValueError, "out of range"):
                runner.validate_device("cuda:4")

    def test_cpu_without_cuda_probe(self):
        with patch("torch.cuda.is_available", side_effect=AssertionError):
            runner.validate_device("cpu")


class ConfigTests(unittest.TestCase):
    exps = Path(__file__).resolve().parents[1] / "exps"

    def config(self, name="50,5", mode="dev", **kwargs):
        path = self.exps / (name+"_cifar100.json") if name else None
        return runner.resolve(path, runner.DEFAULT_CER, mode, **kwargs)

    def test_official_arrays_and_overrides(self):
        cfg = self.config()
        source = json.loads(Path(cfg["official_source"]).read_text(encoding="utf-8-sig"))
        self.assertEqual(cfg["protocol"]["seed"], source["seed"])
        self.assertEqual(cfg["protocol"]["num_workers"], source["num_workers"])
        cfg = self.config("10,10", device="cpu", prefix="check", batch_size=12, seed=7)
        source = json.loads(Path(cfg["official_source"]).read_text(encoding="utf-8-sig"))
        self.assertEqual(cfg["overridden_values"]["device"], source["device"])
        self.assertEqual(cfg["protocol"]["prefix"], "check")
        self.assertEqual(cfg["protocol"]["seed"], [7])
        self.assertEqual(cfg["protocol"]["batch_size"], 12)
        for field in ("epochs", "FB_epoch", "FB_lr_inc", "pool", "sg_num", "milestones"):
            self.assertTrue(cfg["ignored"][field]["reason"])

    def test_algorithm_and_conflicts(self):
        cfg = self.config()
        self.assertEqual(cfg["algorithm"], dict(concept_budgets=[16,32,64], ridge_relative=.001,
                                                mapping_lr=.001, mapping_steps=20, alignment_weight=1))
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"bad.json"
            for k, v in (("ridge_relative", 0), ("mapping_steps", 2.5),
                         ("concept_budgets", [32,32,64]), ("device", 0)):
                f.write_text(json.dumps({**cfg["algorithm"], k:v}))
                with self.assertRaises(ValueError):
                    runner.resolve(None, f, "dev")
        with self.assertRaises(ValueError):
            self.config("", "official")

    def test_task_order_and_counts(self):
        from utils.cer_config import task_sizes
        self.assertEqual(task_sizes(4, 3, 9), (4,3,2))
        labels = np.repeat(np.arange(100),500)
        for name, expected in (("", (30,5,5,5,5)), ("50,5",(50,)+(5,)*10), ("10,10",(10,)*10)):
            sizes = self.config(name)["protocol"]["task_sizes"]
            self.assertEqual(sizes, expected)
            for shuffle in (False,True):
                s = build_dev_split(labels, sizes=sizes, shuffle=shuffle)
                ref = np.random.RandomState(1993).permutation(100) if shuffle else np.arange(100)
                np.testing.assert_array_equal(sum(s.tasks,()), ref[:sum(sizes)])
                self.assertEqual(len(s.indices(len(sizes)-1,True)),100*sum(sizes))

    def test_official_test_handle_only_in_evaluation(self):
        from utils import cer_stream as cs
        train = SimpleNamespace(targets=np.repeat(np.arange(100),500))
        test = SimpleNamespace(targets=np.repeat(np.arange(100),100))
        for mode in ("dev","official"):
            with patch.object(cs,"_local_train",return_value=train), \
                    patch.object(cs,"_SingleSplit",return_value=test) as load, \
                    patch("torch.utils.data.DataLoader",return_value=[]) as loader:
                s = cs.CifarDevStream("fake",None,64,1993,(50,)+(5,)*10,True,mode,8)
                list(s.batches(0,False))
                self.assertEqual(len(loader.call_args.args[0]), 25000 if mode=="official" else 20000)
                self.assertEqual(loader.call_args.kwargs["num_workers"],8)
                load.assert_not_called()
                list(s.batches(1,True))
                subset = loader.call_args.args[0]
                self.assertEqual(len(subset),5500)
                if mode == "official":
                    load.assert_called_once_with("fake",train=False,download=False)
                    self.assertIs(subset.dataset,test)
                else:
                    load.assert_not_called()
                    self.assertIs(subset.dataset,train)

    def test_multiseed_and_multidevice(self):
        from utils.cer_config import DEV
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"mock.json"
            f.write_text(json.dumps(dict(DEV, seed=[2,3], device=["0","1"])))
            with self.assertRaises(ValueError):
                runner.resolve(f,runner.DEFAULT_CER,"dev")
            p = runner.resolve(f,runner.DEFAULT_CER,"dev",device="cpu")["protocol"]
            self.assertEqual(p["seed"],[2,3])

    def test_nondefault_algorithm_reaches_fit(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder / "short"
            path = folder / "params.json"
            alg = dict(concept_budgets=[8,32,48], ridge_relative=.002,
                       mapping_steps=2, mapping_lr=.003, alignment_weight=0)
            path.write_text(json.dumps(alg))
            stream = SyntheticStream()
            args = ["runner","--cer-config",str(path),"--stop-after-task","0","--device","cpu",
                    "--data-root",tmp,"--checkpoint","fake","--output",str(out)]
            with patch.object(sys,"argv",args), patch.object(runner,"CifarDevStream",return_value=stream), \
                    patch.object(runner,"LocalCLIP",return_value=SyntheticEncoder(stream)), \
                    patch.object(runner,"learn_t0", wraps=runner.learn_t0) as fit:
                runner.main()
                self.assertEqual(fit.call_args.kwargs["lr"],.003)
            info = json.loads((out/"T0/mapping_probe.json").read_text())
            self.assertEqual(len(info["steps"]),2)
            self.assertEqual(info["steps"][1]["grad_align_l2"],0.)
            for k in alg["concept_budgets"]:
                rows = json.loads((out/f"T0/E0-{k}/support.json").read_text())
                self.assertEqual(len(rows["ids"][0]),k)
            with np.load(out/"T0/state.npz") as state:
                cov = state["second"] - np.outer(state["means"].mean(0),state["means"].mean(0))
                axes = state["axes"][rows["ids"][0]]
                close(rows["fits"][0]["raw_penalty"],.002*np.trace(axes@cov@axes.T))

    def test_full_100_and_dynamic_stop_via_cli(self):
        import sys
        for name, mode, final in (("50,5","dev",10), ("10,10","official",9),
                                  ("50,5","official",10), ("10,10","dev",9)):
            for stop in (None,1):
                with tempfile.TemporaryDirectory() as tmp:
                    out = Path(tmp)/"out"
                    stream = SyntheticStream()
                    stream.mode = mode
                    sizes = self.config(name,mode)["protocol"]["task_sizes"]
                    stream.split = build_dev_split(stream.y, sizes=sizes,n_train=4,n_dev=2)
                    stream.tasks = stream.split.tasks
                    encoder = SyntheticEncoder(stream)
                    argv = ["run_cer_e0.py","--data-root",tmp,"--checkpoint","fake","--output",str(out),
                            "--device","cpu","--config",str(self.exps/(name+"_cifar100.json")),
                            "--split",mode,"--cer-config",str(runner.DEFAULT_CER)]
                    if stop is not None:
                        argv.extend(["--stop-after-task",str(stop)])
                    with patch.object(sys,"argv",argv), patch.object(runner,"CifarDevStream",return_value=stream), \
                            patch.object(runner,"LocalCLIP",return_value=encoder):
                        runner.main()
                    last = final if stop is None else stop
                    cfg = json.loads((out/"effective_config.json").read_text(encoding="utf8"))
                    self.assertEqual(cfg["tasks"],list(map(list,stream.tasks)))
                    self.assertEqual(cfg["protocol"]["split"],mode)
                    self.assertEqual(cfg["overrides"]["device"],"cpu")
                    self.assertEqual(cfg["stop_after_task"],last)
                    self.assertEqual(len(encoder.train_ids),4*sum(sizes[:last+1]))
                    summary = json.loads((out/"summary.json").read_text())
                    self.assertEqual(len(summary),8)
                    for group, item in summary.items():
                        if group == LEARN:
                            continue
                        stages = item["per_task"]
                        self.assertEqual(len(stages),last+1)
                        close(item["summary"]["A_avg"], np.mean([r["accuracy"] for r in stages]))
                        for key in ("old","new"):
                            close(item["summary"][key.title()+str(last)],stages[-1][key]["accuracy"])


if __name__ == "__main__":
    unittest.main()
