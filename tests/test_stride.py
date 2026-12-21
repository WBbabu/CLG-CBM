import json
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from utils.stride import RESOURCE, Stride, evidence, fuse, predict_views, ridge
from utils.stride_metrics import summarize


def register(s, ids):
    data = json.loads((RESOURCE.parent / "concepts.json").read_text(encoding="utf8"))
    phrases, offsets = [], [0]
    for i in ids:
        phrases.extend(data[str(i)])
        offsets.append(len(phrases))
    s.observe(ids, phrases, offsets)


class StrideTests(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(13)
        self.ids = np.random.RandomState(1993).permutation(100).tolist()
        self.branch = Stride()
        register(self.branch, self.ids[:50])

    def test_real_registry_and_append_only(self):
        s = self.branch
        expected = [4,1,14,8,0,6,7,7,18,3,3,14,9,18,7,11,3,9,7,11,
                    6,11,5,10,7,6,13,15,3,15,0,11,1,10,12,14,16,9,11,5,
                    5,19,8,8,15,13,14,17,18,10,16,4,17,4,2,0,17,4,18,17,
                    10,3,2,12,12,16,12,1,9,19,2,10,0,1,16,12,9,13,15,13,
                    16,19,2,4,6,19,5,5,8,19,18,1,2,15,6,0,17,8,14,13]
        for t in range(11):
            offset = 50 + 5*t
            if t:
                before = s.coarse_ids.copy()
                s.counts = [500] * len(s.columns)  # registry-only simulation
                register(s, self.ids[offset-5:offset])
                self.assertEqual(s.coarse_ids[:len(before)], before)
            self.assertEqual(s.sizes, [18 if t < 2 else 20, 12, 5])
            self.assertEqual([s.coarse_ids[k] for k in s.columns],
                             [expected[i] for i in self.ids[:offset]])
        self.assertNotEqual(s.spec["coarse"][18]["name"], s.spec["coarse"][19]["name"])

    def test_seen_vocabulary_and_no_evidence(self):
        with self.assertRaises(ValueError):
            register(Stride(), [i for i in self.ids[:50] if i != 8])
        self.assertNotIn(12, self.branch.coarse_ids)
        self.assertNotIn(14, self.branch.coarse_ids)
        for key in ("color", "pattern"):
            rows = self.branch.spec[key]
            self.assertEqual(len(set(v["prompt"] for v in rows)), len(rows))
            for v in rows:
                self.assertTrue(all(i in self.ids[:50] for i, _ in v["sources"]))
        with self.assertRaises(ValueError):
            fuse(torch.ones(1, 3), torch.full((1, 3), math.nan),
                 torch.ones(1), torch.ones(1, dtype=torch.bool))

    def test_teacher_alignment_history_and_duplicate(self):
        s = self.branch
        net = SimpleNamespace(device="cpu", convnet=SimpleNamespace(encode_text=lambda x: x))
        def tokenize(prompts):
            return torch.eye(24)[:len(prompts)]
        xs, ys = [], []
        for t, (start, end) in enumerate([(0, 50), (50, 55), (55, 60)]):
            if t:
                register(s, self.ids[start:end])
            x = F.normalize(torch.randn((end-start)*10, 24, generator=self.rng))
            y = torch.arange(start, end).repeat_interleave(10)
            ids = torch.randperm(len(x), generator=self.rng)
            with self.assertRaises(ValueError):
                s.collect(t, x, y, ids*0, net, tokenize)
            s.collect(t, x[ids], y[ids], ids, net, tokenize)
            with self.assertRaises(ValueError):
                s.collect(t, x, y, torch.arange(len(x)), net, tokenize)
            xs.append(x)
            ys.append(y)
            a = torch.cat(xs).double()
            true = torch.tensor(s.columns)[torch.cat(ys)]
            target = torch.cat([F.one_hot(true, s.sizes[0]),
                                F.one_hot(a[:, :12].argmax(1), 12),
                                F.one_hot(a[:, :5].argmax(1), 5)], 1).double()
            torch.testing.assert_close(s.total[0], a.T @ a)
            torch.testing.assert_close(s.total[1], a.T @ target)
            torch.testing.assert_close(s.validation[1], a[9::10].T @ target[9::10])

    def test_recovered_ridge_matches_weighted_samples(self):
        a = torch.randn(50, 6, generator=self.rng, dtype=torch.double)
        sizes = [4, 3, 5]
        b = torch.cat([F.one_hot(torch.randint(k, (50,), generator=self.rng), k)
                       for k in sizes], 1).double()
        for width in [4, 9]:
            w = torch.randn(width, 6, generator=self.rng, dtype=torch.double)
            z = a @ w.T
            actual = ridge(w, (a.T @ a, a.T @ b), (a[:5].T @ a[:5], a[:5].T @ b[:5]), sizes)
            for y, r in zip(b.split(sizes, 1), actual.split(sizes, 1)):
                def solve(start, eta):
                    gram = z[start:].T @ z[start:]
                    return torch.linalg.solve(gram + eta * gram.diag().mean() *
                                              torch.eye(width, dtype=torch.double), z[start:].T @ y[start:])
                best = min((.01, .001, .1), key=lambda e: (z[:5] @ solve(5, e) - y[:5]).square().sum())
                torch.testing.assert_close(r, solve(0, best))

    def test_independent_groups(self):
        logits = torch.randn(7, 10, generator=self.rng)
        texts = [torch.randn(k, 6, generator=self.rng) for k in (2, 3, 5)]
        vectors, peaks, _ = evidence(logits, texts)
        for i, (g, h) in enumerate(zip(logits.split([2, 3, 5], 1), texts)):
            p = g.softmax(1)
            torch.testing.assert_close(peaks[:, i], p.max(1).values)
            torch.testing.assert_close(vectors[:, i], F.normalize(p @ h) * peaks[:, i:i+1])

    def test_f5_population_alignment_and_guards(self):
        s = torch.tensor([[0., 1., 2.]]).repeat(4, 1)
        b = torch.tensor([[5., 1., 0.], [1., 1., 1.], [2., 2., 1.], [1., 2., 3.]])
        result, ok = fuse(s, b, torch.full((4,), .7), torch.tensor([True]*3+[False]))
        self.assertEqual(ok.tolist(), [True, False, True, False])
        torch.testing.assert_close(result[~ok], s[~ok])

    def test_eight_views(self):
        s = torch.randn(7, 6, generator=self.rng)
        g = torch.randn(7, 10, generator=self.rng)
        texts = [torch.randn(k, 6, generator=self.rng) for k in (2, 3, 5)]
        classes = F.normalize(torch.randn(6, 6, generator=self.rng))
        views, info = predict_views(s, g, texts, classes)
        self.assertEqual(len(views), 8)
        torch.testing.assert_close(views["unity"], s)
        vectors, peaks, _ = evidence(g, texts)
        u = -(s.softmax(1)*s.log_softmax(1)).sum(1)/math.log(6)
        for name, idx in zip(("full","coarse","visual","minus_coarse","minus_color","minus_pattern"),
                             ([0,1,2],[0],[1,2],[1,2],[0,2],[0,1])):
            aux = F.normalize(vectors[:, idx].sum(1)) @ classes.T
            confidence = peaks if name.startswith("minus") else peaks[:, idx]
            alpha = (.1 + u * confidence.mean(1)).clamp(0, 1)
            if name == "full":
                torch.testing.assert_close(views["auxiliary"], aux)
                torch.testing.assert_close(info[:, 6], alpha)
            ref = s + (alpha*s.std(1)/aux.std(1))[:, None]*(aux-aux.mean(1, keepdim=True))
            torch.testing.assert_close(views[name], ref)
        zero, _ = predict_views(s, g, [torch.zeros_like(t) for t in texts], classes)
        torch.testing.assert_close(zero["full"], s)

    def test_metrics(self):
        y = torch.tensor([0, 1, 2, 3])
        views = {"unity": torch.eye(4)[[0,0,2,0]], "full": torch.eye(4)[[2,1,3,0]]}
        hist = {}
        predictions = {k: v.argmax(1) for k,v in views.items()}
        rows, _, _, flips = summarize([(y, views, torch.ones(4,9), predictions)], 2, 1, hist)
        row = rows["full"]
        self.assertEqual([row[k] for k in ("old_to_new","new_to_old","old_within","new_within")],
                         [1,1,0,1])
        self.assertEqual((row["all_paired"]["net"], flips), (-1,3))
        self.assertAlmostEqual(row["ece"], math.e/(math.e+3)-.25, places=6)
        self.assertAlmostEqual(row["nll"], math.log(math.e+3)-.25, places=6)

    def test_holdout_precedes_full_refit(self):
        # One held-out row has enough leverage to reverse every full-fit argmax.
        x = torch.tensor([[1.], [4.]], dtype=torch.double)
        y = torch.eye(2, dtype=torch.double).repeat(1, 3)
        total = (x.T @ x, x.T @ y)
        val = (x[1:].T @ x[1:], x[1:].T @ y[1:])
        args = (torch.eye(1), total, val, [2, 2, 2])
        expected = ridge(*args)
        state = torch.get_rng_state()
        with self.assertLogs(level="INFO") as logs:
            result = ridge(*args, holdout=(x[1:], torch.ones(1, 3)), task=2)
        rows = [json.loads(line.split("ridge_holdout=")[1]) for line in logs.output
                if "ridge_holdout=" in line]
        self.assertEqual([r["group"] for r in rows], ["P01", "P02", "P03"])
        self.assertTrue(all(r["agreement"] == 0 and r["n"] == 1 for r in rows))
        self.assertEqual(result.view(3, 2).argmax(1).tolist(), [1, 1, 1])
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(torch.equal(expected, result))

    def test_per_class_proxies_and_current_only_holdout(self):
        net = SimpleNamespace(device="cpu", convnet=SimpleNamespace(encode_text=lambda x: x),
                              explainer=SimpleNamespace(weight=torch.eye(64)))
        s = self.branch
        for task, (start, end) in enumerate([(0, 50), (50, 55)]):
            if task:
                register(s, self.ids[start:end])
            y = torch.arange(start, end).repeat_interleave(10)
            x = torch.eye(64)[y % 5]
            idx = torch.randperm(len(x), generator=self.rng)
            with self.assertLogs(level="INFO") as logs:
                s.collect(task, x[idx], y[idx], idx, net, lambda prompts: torch.eye(64)[:len(prompts)])
                s.fit(net, torch.eye(64)[:end])
            self.assertFalse(hasattr(s, "_holdout"))
            rows = [json.loads(line.split("proxy_by_class=")[1]) for line in logs.output
                    if "proxy_by_class=" in line]
            self.assertEqual(len(rows), 2*(end-start))
            for row in rows:
                i = row["incremental_id"]
                self.assertEqual(row["fine_id"], self.ids[i])
                size = {"P02": 12, "P03": 5}[row["group"]]
                self.assertEqual(row["counts"], [10*int(j == i%5) for j in range(size)])
                self.assertEqual(row["ratios"], [n/10 for n in row["counts"]])
                self.assertEqual(row["empty_indices"], [j for j in range(size) if j != i%5])
            held = [json.loads(line.split("ridge_holdout=")[1]) for line in logs.output
                    if "ridge_holdout=" in line]
            self.assertEqual([h["n"] for h in held], [end-start]*3)
