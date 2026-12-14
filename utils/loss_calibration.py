import numpy as np
import torch
from scipy.optimize import minimize
from torch import nn


class LossCalibration(nn.Module):
    amplitude = 2.0

    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(3))

    def forward(self, logits, known):
        if known == 0:
            return logits, logits.new_zeros(len(logits))
        old, new = logits[:, :known], logits[:, known:]
        w_old, w_new, bias = self.weights.unbind()
        delta = self.amplitude * torch.tanh(w_old * old.amax(1) + w_new * new.amax(1) + bias)
        half = delta[:, None] / 2
        return torch.cat((old + half, new - half), dim=1), delta


def prediction_metrics(pred, labels, known):
    old = labels < known
    pred_old = pred < known
    correct = pred == labels
    return dict(old_accuracy_pct=float(100 * correct[old].mean()) if old.any() else None,
                new_accuracy_pct=float(100 * correct[~old].mean()),
                old_to_new=int((old & ~pred_old).sum()), new_to_old=int((~old & pred_old).sum()),
                old_to_wrong_old=int((old & pred_old & ~correct).sum()),
                new_to_wrong_new=int((~old & ~pred_old & ~correct).sum()))


def donor_split(labels, relations, known, total, source_ids, train_targets):
    """Assign a fold by original training identity, shared by every MPPA copy."""
    if labels.shape != source_ids.shape or np.any((labels < 0) | (labels >= total)):
        raise ValueError("Unexpected training rows")
    folds = [[], []]
    sources = {c: np.flatnonzero(train_targets == c) for c in range(known, total)}
    for c in range(total):
        donor = int(relations[c]) if c < known else c
        rows = np.flatnonzero(labels == c)
        # Always restore donor order from source IDs, even after a row permutation.
        rows = rows[np.argsort(source_ids[rows])]
        if donor not in sources or not np.array_equal(source_ids[rows], sources[donor]):
            raise ValueError("Missing, duplicated or misassigned MPPA donor sample")
        count = min(50, len(rows) // 2)
        start = 300 if len(rows) >= 400 else 0
        for j in range(2):
            folds[j].append(rows[start+j*count:start+(j+1)*count])
    stats, learn = map(np.concatenate, folds)
    if np.intersect1d(source_ids[stats], source_ids[learn]).size:
        raise RuntimeError("CPIR fit sets share a source sample")
    return stats, learn


def _normalize(x):
    norms = torch.linalg.vector_norm(x.float(), dim=-1, keepdim=True)
    if not torch.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid CLIP vector or prototype")
    return x.float() / norms


class CPIR:
    """Conditional Prototype Intra-group Reranking. No model references or persistent samples."""

    def __init__(self, known, prototypes):
        self.known = known
        self.prototypes = _normalize(prototypes.detach())
        self.coef = np.zeros((2, 3), dtype=np.float64)  # old, new; descending powers
        self.ready = np.zeros(2, dtype=bool)
        self.beta = 0.0
        self.status = "identity"
        self.n_pair = 0

    @torch.no_grad()
    def pairs(self, features, raw, v2, ranking):
        if raw.shape != v2.shape or raw.shape[1] != len(self.prototypes):
            raise ValueError("Unexpected class range")
        if not torch.isfinite(raw).all() or not torch.isfinite(v2).all():
            raise ValueError("Nonfinite classifier scores")
        # Use the historical topk winner even when argmax would break ties differently.
        c1 = ranking[:, 0]
        new = c1 >= self.known
        mask = (torch.arange(raw.shape[1], device=raw.device) >= self.known) == new[:, None]
        mask.scatter_(1, c1[:, None], False)
        c2 = raw.masked_fill(~mask, -torch.inf).argmax(1)
        valid = mask.any(1)
        c2 = torch.where(valid, c2, c1)
        i = torch.arange(len(raw), device=raw.device)
        m = raw[i, c1].double() - raw[i, c2].double()
        # A tie for the winning score may be broken differently by another topk call.
        unique = (v2 == v2[i, c1, None]).sum(1) == 1
        x = _normalize(features)

        def support(c):
            return (x[:, None, :] * self.prototypes[c]).sum(-1).amax(1).double()

        q1, q2 = support(c1), support(c2)
        fields = dict(top1=c1, top2=c2.masked_fill(~valid, -1), group_v2=new.long(),
                      M=m, Q1=q1, Q2=q2, H=q2-q1, valid_pair=valid,
                      can_swap=valid & unique & (m > 0))
        return {k: v.cpu().numpy() for k, v in fields.items()}

    def residual(self, pair):
        g = pair['group_v2']
        a, b, c = self.coef[g].T
        mu = (a * pair['M'] + b) * pair['M'] + c
        return mu, np.where(self.ready[g] & pair['valid_pair'], pair['H'] - mu, 0.)

    def fit(self, stats, learn, labels):
        # Unfiltered predicted groups for the quadratic, true-in-pair only for CE.
        self.beta = 0.
        self.n_pair = 0
        self.ready.fill(False)
        self.coef.fill(0.)
        self.status = "insufficient"
        for g in range(2):
            take = (stats['group_v2'] == g) & stats['valid_pair']
            m, h = stats['M'][take], stats['H'][take]
            if len(np.unique(m)) < 3 or not np.isfinite([m, h]).all():
                continue
            try:
                coef, _, rank, *_ = np.polyfit(m, h, 2, full=True)
            except np.linalg.LinAlgError:
                continue
            if rank == 3 and np.isfinite(coef).all():
                self.coef[g] = coef
                self.ready[g] = True
        first = labels == learn['top1']
        take = (first | (labels == learn['top2'])) & learn['valid_pair']
        take &= self.ready[learn['group_v2']]
        self.n_pair = int(take.sum())
        m = learn['M'][take]
        e = self.residual(learn)[1][take]
        sign = np.where(first[take], -1., 1.)
        if len(m) < 2 or not np.isfinite([m, e]).all() or not np.any(e):
            return

        def objective(b):
            return np.logaddexp(0., sign * (m - b[0] * e)).mean()

        result = minimize(objective, [0.], bounds=[(0., None)], tol=1e-10)
        if result.success and np.isfinite(result.fun) and np.isfinite(result.x[0]):
            self.beta = float(result.x[0])
            self.status = "ok"
        else:
            self.status = "optimizer_failed"

    def apply(self, pair, v2, ranking):
        mu, e = self.residual(pair)
        corrected = pair['M'] - self.beta * e
        if not np.isfinite([mu, e, corrected]).all():
            raise ValueError("Nonfinite CPIR diagnostics")
        flip = (corrected < 0) & pair['can_swap'] & (self.beta > 0) & (self.known > 0)
        i = np.flatnonzero(flip)
        a, b = pair['top1'][i], pair['top2'][i]
        scores, order = v2.copy(), ranking.copy()
        # Permute class identities in the original ranking, even if c2 was outside top-k.
        scores[i, a], scores[i, b] = v2[i, b], v2[i, a]
        order[i] = np.where(ranking[i] == b[:, None], a[:, None], ranking[i])
        order[i, 0] = b
        group = (order[:, 0] >= self.known).astype(np.int64)
        if not np.array_equal(group, pair['group_v2']):
            raise RuntimeError("CPIR changed a group decision")
        return order, dict(pair, conditional_mean=mu, E_B=e, M_prime=corrected,
                           flipped=flip, v2_pred=ranking[:, 0], b_pred=order[:, 0],
                           group_b=group, b_adjusted_logits=scores)
