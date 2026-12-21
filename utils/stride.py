"""STRIDE-Base. Training-only CLIP teacher, final classification from raw CSV."""
import json
import logging
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from utils.stride_metrics import summarize

# Project adaptation values, not verified paper hyperparameters.
ALPHA_MIN, BETA = 0.1, 1.0
EPS = 10 * torch.finfo(torch.float32).eps
RESOURCE = Path(__file__).resolve().parents[1] / "data/cifar100/stride_attributes.json"


def finite(x):
    if not torch.isfinite(x).all():
        raise ValueError("Non-finite STRIDE input or result")
    return x


def check_sources(groups, ids, phrases, offsets):
    seen = {int(i): phrases[a:b] for i, a, b in zip(ids, offsets, offsets[1:])}
    for group in groups:
        for value in group:
            for i, j in value["sources"]:
                if i not in seen or not 0 <= j < len(seen[i]) or not seen[i][j].strip():
                    raise ValueError(f"Missing T0 STRIDE source {i}[{j}]")


def ridge(weight, total, validation, sizes, *, holdout=None, task=None):
    """Select trace-scaled penalty per group on held-out training rows only."""
    w = weight.double().cpu()

    def project(stats):
        s, d = stats
        return w @ s @ w.T, w @ d

    gram, rhs = project(total)
    gv, bv = project(validation)
    train = gram - gv
    if train.diag().mean() <= 0:
        raise ValueError("Empty STRIDE training projection")

    def solve(g, b, eta):
        a = (g + g.T) / 2
        a.diagonal().add_(eta * g.diag().mean())
        return torch.cholesky_solve(b, torch.linalg.cholesky(a))

    errors = []
    candidates = []
    grid = (.01, .001, .1)
    for eta in grid:
        r = solve(train, rhs - bv, eta)
        candidates.append(r.split(sizes, dim=1))
        # SSE without the constant sum ||Y||^2.
        terms = (r * (gv @ r - 2 * bv)).sum(0)
        errors.append(torch.stack([v.sum() for v in terms.split(sizes)]))
    best = finite(torch.stack(errors)).argmin(0).tolist()
    logging.info("STRIDE ridge eta=%s", [grid[i] for i in best])
    if holdout is not None:
        # Only current new-class rows. The selected candidates exclude ALL
        # held-out rows; neither test data nor the final refit is used here.
        features, labels = holdout
        z = features.double() @ w.T
        n = len(z)
        for k, i in enumerate(best):
            pred = (z @ candidates[i][k]).argmax(1)
            hits = int((pred == labels[:, k]).sum())
            logging.info("STRIDE task=%d ridge_holdout=%s", task, json.dumps(dict(
                scope="current_new_classes", group=f"P{k+1:02d}", n=n,
                correct=hits, agreement=hits / n if n else None)))
    solutions = {i: solve(gram, rhs, grid[i]).split(sizes, dim=1) for i in set(best)}
    return finite(torch.cat([solutions[i][k] for k, i in enumerate(best)], dim=1))


def evidence(logits, texts):
    # Equations 5-6. Group expectations use the original CLIP text outputs.
    probs = [v.softmax(1) for v in logits.split([len(t) for t in texts], dim=1)]
    vectors = torch.stack([p @ t for p, t in zip(probs, texts)], dim=1)
    peaks = torch.stack([p.amax(1) for p in probs], dim=1)
    norms = vectors.norm(dim=2)
    return F.normalize(vectors, dim=2) * peaks.unsqueeze(2), peaks, norms


def fuse(scores, auxiliary, alpha, usable):
    finite(scores)
    finite(auxiliary)
    finite(alpha)
    ss = scores.std(1, unbiased=False)
    sb = auxiliary.std(1, unbiased=False)
    ok = usable & (sb > EPS) & (ss > EPS)
    delta = auxiliary - auxiliary.mean(1, keepdim=True)
    result = scores + delta * (alpha * ss / sb.clamp_min(EPS))[:, None]
    return finite(torch.where(ok[:, None], result, scores)), ok


def predict_views(scores, logits, texts, classes):
    scores = finite(scores.float())
    vectors, peaks, norms = evidence(finite(logits), texts)
    logp = scores.log_softmax(1)
    entropy = -(logp.exp() * logp).sum(1) / math.log(scores.size(1))
    views = {"unity": scores}
    groups = {"full": [0, 1, 2], "coarse": [0], "visual": [1, 2],
              "minus_coarse": [1, 2], "minus_color": [0, 2], "minus_pattern": [0, 1]}
    for name, idx in groups.items():
        pooled = vectors[:, idx].sum(1)
        valid = (norms[:, idx] > EPS).all(1) & (pooled.norm(dim=1) > EPS)
        aux = finite(F.normalize(pooled) @ classes.T)
        if name.startswith("minus_"):
            alpha = full_alpha
        else:
            alpha = (ALPHA_MIN + BETA * entropy * peaks[:, idx].mean(1)).clamp(0, 1)
        views[name], ok = fuse(scores, aux, alpha, valid)
        if name == "full":
            views["auxiliary"] = aux
            full_alpha, used = alpha, ok
    info = torch.cat([peaks, norms, full_alpha[:, None], used[:, None].float(),
                      views["auxiliary"].std(1, unbiased=False)[:, None]], dim=1)
    return views, info


class Stride:
    def __init__(self):
        self.spec = json.loads(RESOURCE.read_text(encoding="utf8"))
        self.coarse_ids = []
        self.columns = []
        self.fine_ids = []
        self.counts = []
        self.task = -1
        self.history = {}
        self.texts = None
        self.total = self.validation = None

    def observe(self, ids, phrases, offsets):
        if len(self.columns) != len(self.counts):
            raise ValueError("Previous STRIDE registration still pending")
        if not self.columns:
            check_sources([self.spec["color"], self.spec["pattern"]], ids, phrases, offsets)
        lookup = {i: k for k, row in enumerate(self.spec["coarse"]) for i in row["fine"]}
        current = [lookup[int(i)] for i in ids]
        self.fine_ids.extend(int(i) for i in ids)
        self.coarse_ids.extend(sorted(set(current) - set(self.coarse_ids)))
        self.columns.extend(self.coarse_ids.index(k) for k in current)
        self.sizes = [len(self.coarse_ids), len(self.spec["color"]), len(self.spec["pattern"])]
        logging.info("STRIDE registration coarse=%s sizes=%s", self.coarse_ids, self.sizes)

    @torch.no_grad()
    def collect(self, task, features, labels, indices, network, tokenize):
        if task != self.task + 1:
            raise ValueError("Duplicate or out-of-order STRIDE task")
        if len(labels) != len(features) or len(indices) != len(features):
            raise ValueError("STRIDE batch length mismatch")
        order = indices.argsort()
        if not torch.equal(indices[order], torch.arange(len(features))):
            raise ValueError("Incomplete or repeated STRIDE training indices")
        x, y = finite(features[order].float()), labels[order].long()
        new = list(range(len(self.counts), len(self.columns)))
        if y.unique().tolist() != new or not new:
            raise ValueError("STRIDE requires exactly current training classes")

        def encode(prompts):
            device = network.device
            h = finite(network.convnet.encode_text(tokenize(prompts).to(device)).float().cpu())
            if (h.norm(dim=1) <= EPS).any():
                raise ValueError("Empty attribute text")
            return h

        coarse = encode(["A photo of " + self.spec["coarse"][k]["name"] + "."
                         for k in self.coarse_ids])
        if self.texts is None:
            self.texts = [coarse] + [encode([v["prompt"] for v in self.spec[key]])
                                     for key in ("color", "pattern")]
        self.texts[0] = coarse
        targets = [torch.tensor(self.columns)[y]]
        for h in self.texts[1:]:
            similarities = F.normalize(x) @ F.normalize(h).T
            targets.append(similarities.argmax(1))
            top = similarities.topk(2).values
            gap = top[:, 0] - top[:, 1]
            logging.info("STRIDE proxy ties=%d mean_gap=%.6g", (gap == 0).sum(), gap.mean())
        target = torch.cat([F.one_hot(t, k) for t, k in zip(targets, self.sizes)], 1)
        logging.info("STRIDE task=%d target_histogram=%s", task, target.sum(0).tolist())
        held = torch.zeros(len(y), dtype=torch.bool)
        for i in new:
            rows = torch.where(y == i)[0]
            held[rows[9::10]] = True
            self.counts.append(len(rows))
            for k in (1, 2):
                counts = torch.bincount(targets[k][rows], minlength=self.sizes[k])
                logging.info("STRIDE task=%d proxy_by_class=%s", task, json.dumps(dict(
                    fine_id=self.fine_ids[i], incremental_id=i, group=f"P{k+1:02d}",
                    n=len(rows), counts=counts.tolist(), ratios=(counts.double()/len(rows)).tolist(),
                    empty_indices=torch.where(counts == 0)[0].tolist())))

        # Boolean indexing copies only this task's held-out rows until fit().
        self._holdout = (x[held], torch.stack([t[held] for t in targets], dim=1))

        def update(mask, previous):
            a, b = x[mask].double(), target[mask].double()
            s, d = a.T @ a, a.T @ b
            if previous is not None:
                old_s, old_d = previous
                s += old_s
                # New coarse columns go BEFORE the two fixed proxy groups.
                k = old_d.size(1) - sum(self.sizes[1:])
                d[:, :k] += old_d[:, :k]
                d[:, self.sizes[0]:] += old_d[:, k:]
            return s, d

        self.total = update(slice(None), self.total)
        self.validation = update(held, self.validation)
        logging.info("STRIDE training rows=%d held=%d", len(y), held.sum())
        self.task = task

    @torch.no_grad()
    def fit(self, network, tokens):
        w = network.explainer.weight
        holdout = self._holdout
        del self._holdout
        r = ridge(w, self.total, self.validation, self.sizes, holdout=holdout, task=self.task)
        del holdout
        self.slopes = r.to(w.device, torch.float32)
        self.values = [h.to(w.device) for h in self.texts]
        names = finite(network.convnet.encode_text(tokens.to(w.device)).float())
        if len(names) != len(self.columns) or (names.norm(dim=1) <= EPS).any():
            raise ValueError("Invalid STRIDE class text")
        self.classes = F.normalize(names)

    def evaluate(self, scores, csv):
        return predict_views(scores, csv.float() @ self.slopes, self.values, self.classes)

    def report(self, batches, known):
        self.metrics, self.seen, self.used, self.flips = summarize(
            batches, known, self.task, self.history)
