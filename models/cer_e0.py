"""Explicit semantic bottlenecks for the CER P1A development protocol."""
from dataclasses import dataclass
import re

import numpy as np

from utils.cer_resources import measure
from utils.cer_statistics import rank_concepts, ridge, unit_rows

FULL = "E0-Full"
BIRTH = "E0-Full-Birth"
LEARN = "E0-Learn-T0"
INC = "E0-Learn-Inc-32"
FROZEN = "E0-T0Frozen-32"
BUDGETS = (16, 32, 64)


class ConceptPool:
    """IDs assigned on arrival. Text never re-encoded or removed retroactively."""
    def __init__(self):
        self.records = []
        self.ids = {}
        self.axes = None

    def extend(self, t, arrivals, encode):
        fresh = []
        for c, name, raw in arrivals:
            term = " ".join(raw.split())
            if not term:
                raise ValueError(f"empty concept for class {c}")
            key = term.casefold()
            if key not in self.ids:
                self.ids[key] = len(self.records)
                self.records.append({"id": len(self.records), "text": term,
                                     "born": t, "sources": [], "flags": []})
                fresh.append(term)
            row = self.records[self.ids[key]]
            row["sources"].append({"class": c, "task": t, "raw": raw})
            # Lexical audit only. No mining later class names to filter earlier terms.
            if re.search(r"\b" + re.escape(name.casefold()) + r"\b", key):
                row["flags"].append("source_class_name")
            if re.search(r"\b(smell|taste|sound|flavor|touch|scent)\w*\b", key):
                row["flags"].append("check_nonvisual")
            row["flags"] = sorted(set(row["flags"]))
        if fresh:
            axes = unit_rows(encode(fresh))
            if len(axes) != len(fresh):
                raise ValueError("one direction required per text concept")
            self.axes = axes if self.axes is None else np.vstack((self.axes, axes))
        if self.axes is None:
            raise ValueError("empty initial concept pool")


@dataclass(frozen=True)
class Head:
    classes: tuple
    support: tuple
    weight: np.ndarray   # rows on explicit cosine responses, zeros outside support
    bias: np.ndarray
    fit: tuple

    def scores(self, concepts):
        """The only prediction interface. No visual feature argument."""
        return concepts @ self.weight.T + self.bias

    def rows(self, count):
        return Head(self.classes[:count], self.support[:count], self.weight[:count],
                    self.bias[:count], self.fit[:count])


def carry(old, current):
    n = len(old.classes)
    if old.classes != current.classes[:n]:
        raise ValueError("non-prefix class sequence")
    weights = current.weight.copy()
    weights[:n] = 0.
    weights[:n, :old.weight.shape[1]] = old.weight
    return Head(current.classes, old.support + current.support[n:], weights,
                np.r_[old.bias, current.bias[n:]], old.fit + current.fit[n:])


def fit_head(stats, axes, supports, relative=1e-3, fixed_penalties=None):
    """One factorization per distinct support, shared by all its class rows."""
    n, m = len(stats.classes), len(axes)
    if len(supports) != n:
        raise ValueError("one support per seen class required")
    weights = np.zeros((n, m))
    bias = np.empty(n)
    fits = [None] * n
    groups = {}
    for i, support in enumerate(supports):
        groups.setdefault(support, []).append(i)
    for support, rows in groups.items():
        ids = np.asarray(support, dtype=int)
        if not len(ids) or min(ids) < 0 or max(ids) >= m or len(set(support)) != len(ids):
            raise ValueError("invalid semantic support")
        penalty = None if fixed_penalties is None else fixed_penalties[rows[0]]
        with measure("ridge_fit"):
            w, b, info = ridge(stats, axes[ids], rows, relative,
                               thin=len(ids) > axes.shape[1], fixed_penalty=penalty)
        weights[np.ix_(rows, ids)] = w
        bias[rows] = b
        for i in rows:
            fits[i] = info
    return Head(stats.classes, tuple(supports), weights, bias, tuple(fits))


def fit_phase(stats, axes, previous, new_classes, relative=1e-3, budgets=BUDGETS):
    new_classes = tuple(new_classes)
    if stats.classes[-len(new_classes):] != new_classes:
        raise ValueError("class order must follow the task stream")
    old_count = len(stats.classes) - len(new_classes)
    if old_count and previous[FULL].classes != stats.classes[:old_count]:
        raise ValueError("previous and current class order disagree")
    with measure("concept_ranking"):
        ranking = rank_concepts(stats, axes, new_classes)
    full_ids = tuple(range(len(axes)))
    all_rows = (full_ids,) * len(stats.classes)
    heads = {FULL: fit_head(stats, axes, all_rows, relative)}
    birth = previous[BIRTH].support if old_count else ()
    birth += (full_ids,) * len(new_classes)
    heads[BIRTH] = heads[FULL] if birth == all_rows else fit_head(stats, axes, birth, relative)
    for k in budgets:
        name = f"E0-{k}"
        supports = previous[name].support if old_count else ()
        supports += tuple(tuple(map(int, ranking[c][0][:k])) for c in new_classes)
        heads[name] = fit_head(stats, axes, supports, relative)
    return heads, ranking


def matched_head(stats, axes, baseline):
    return fit_head(stats, axes, baseline.support,
                    fixed_penalties=[entry["raw_penalty"] for entry in baseline.fit])


def extend_axes(previous, original):
    """Never write through to the shared text bank or a prior phase's state."""
    return np.vstack((previous, original[len(previous):]))


def active_concepts(baseline, old_count, first_new):
    """First appearance in the vocabulary AND selected by an arriving class."""
    fresh_rows = baseline.support[old_count:]
    selected = np.concatenate(fresh_rows)
    used, counts = np.unique(selected, return_counts=True)
    active = used[used >= first_new]
    per_class = {}
    for c, support in zip(baseline.classes[old_count:], fresh_rows):
        n = sum(int(j >= first_new) for j in support)
        per_class[str(c)] = {"learnable": n, "reused_old": len(support) - n}
    n_fresh = baseline.weight.shape[1] - first_new
    return active, {"new_concept_count": n_fresh, "active_new_concept_count": len(active),
                    "reused_old_concept_count": int((used < first_new).sum()),
                    "new_concept_coverage": len(active) / n_fresh if n_fresh else None,
                    "shared_active_new_count": int(((used >= first_new) & (counts > 1)).sum()),
                    "per_new_class": per_class}


class MappingObjective:
    """Only the selected new directions are parameters. Historical images never enter.

    Each fitted row has its own support. We can omit constant rows that do not
    depend on the active axes. Covariance and cross moments still cover ALL classes.
    """
    def __init__(self, x, stats, axes, baseline, active, device):
        import torch
        self.n = len(stats.classes)
        active_set = set(active)
        rows = [i for i, support in enumerate(baseline.support) if active_set.intersection(support)]
        frozen = sorted(set().union(*(baseline.support[i] for i in rows)) - active_set)
        local = {idx: j for j, idx in enumerate([*active, *frozen])}
        width = max(len(baseline.support[i]) for i in rows)
        indices = np.full((len(rows), width), len(local), dtype=np.int64)
        for j, i in enumerate(rows):
            indices[j, :len(baseline.support[i])] = [local[idx] for idx in baseline.support[i]]

        def tensor(values):
            cpu = torch.as_tensor(values)
            with measure("map_h2d", gpu=True, transfer_bytes=cpu.numel() * cpu.element_size()):
                return cpu.to(device)

        self.f = tensor(np.asarray(x, dtype=np.float64))
        self.reference = tensor(axes[active])
        # Last row is constant zero for a short support, never a real concept.
        self.frozen = tensor(np.vstack((axes[frozen], np.zeros((1, axes.shape[1])))))
        self.cov = tensor(stats.covariance)
        self.q = tensor((stats.means[rows] - stats.mean) / self.n)
        self.ids = tensor(indices)
        self.reg = tensor(np.array([baseline.fit[i]["raw_penalty"] for i in rows]))
        self.eye = torch.eye(width, dtype=torch.float64, device=device)

    def regression(self, raw):
        import torch
        from torch.nn.functional import normalize

        table = torch.cat((normalize(raw, dim=1), self.frozen))
        selected = table[self.ids]
        # Envelope theorem: differentiate the minimized objective holding
        # its exact ridge optimum fixed. The optimal intercept is profiled out.
        with torch.no_grad():
            gram = (selected @ self.cov) @ selected.transpose(1, 2)
            rhs = selected @ self.q.unsqueeze(-1)
            w = torch.linalg.solve(gram + self.reg[:, None, None] * self.eye, rhs).squeeze(-1)
        slopes = (w[:, :, None] * selected).sum(1)
        loss = ((slopes @ self.cov) * slopes - 2 * slopes * self.q).sum()
        return loss + (self.reg[:, None] * w.square()).sum() + len(w) * (1 - 1 / self.n) / self.n

    def alignment(self, raw):
        """Cubic column cosine restricted to this task's training features."""
        from torch.nn import functional as F
        for start in range(0, len(raw), 128):
            part = slice(start, start + 128)
            target = (self.f @ self.reference[part].T).pow(3)
            pred = (self.f @ F.normalize(raw[part], dim=1).T).pow(3)
            yield F.cosine_similarity(pred, target, dim=0, eps=1e-14)

    def backward(self, raw, alignment_weight=1., *, trace=False):
        """Accumulate the actual Adam gradient, logging both component norms."""
        import torch
        raw.grad = None
        regression = self.regression(raw)
        regression.backward()
        grad_cls = raw.grad.detach().clone()
        aligned = raw.new_zeros(())
        for cosines in self.alignment(raw):
            sim = cosines.sum() / len(raw)
            (-alignment_weight * sim).backward()
            aligned += sim.detach()
        values = torch.stack((regression.detach(), aligned, grad_cls.norm(),
                              (raw.grad - grad_cls).norm(), raw.grad.norm()))
        with measure("map_d2h", gpu=True, transfer_bytes=values.numel() * 8):
            host = values.cpu().numpy()
        if not np.isfinite(host).all():
            raise ArithmeticError("nonfinite concept loss or gradient")
        loss, alignment, cls, align, total = map(float, host)
        if trace:
            self.components = (grad_cls, raw.grad.detach() - grad_cls)
        return {"ridge": loss, "alignment": alignment, "grad_cls_l2": cls,
                "grad_align_l2": align, "grad_total_l2": total,
                "align_over_cls": align / cls if cls else None}


def learn_active(x, stats, initial, baseline, old, first_new, steps=20, lr=1e-3, device="cpu", alignment_weight=1.):
    """Optimize new rows only. Return the refitted head, directions and learning audit."""
    import torch
    from torch.nn import functional as F

    old_count = len(old.classes) if old is not None else 0
    if (baseline.classes != stats.classes or len(x) != stats.counts[old_count:].sum()
            or (old is not None and old.classes != stats.classes[:old_count])
            or steps < 0 or lr <= 0):
        raise ValueError("mapping requires exactly this phase's features and merged statistics")
    active, audit = active_concepts(baseline, old_count, first_new)
    if any(j >= first_new for s in baseline.support[:old_count] for j in s):
        raise ValueError("historical sparse rows may not acquire new concepts")
    audit.update(concept_ids=active.tolist(), steps=[], train_alignment=[],
                 trained_count=len(active) if steps else 0,
                 skipped_no_active=not len(active), affected_loss_only=True)
    mapped = initial.copy()
    if len(active):
        objective = MappingObjective(x, stats, initial, baseline, active, device)
        raw = torch.nn.Parameter(objective.reference.clone())
        optimizer = torch.optim.Adam([raw], lr=lr)
        for step in range(steps):
            audit["steps"].append({"step": step, **objective.backward(raw, alignment_weight)})
            optimizer.step()
            with torch.no_grad():
                raw.copy_(F.normalize(raw, dim=1))
        with torch.no_grad():
            learned = F.normalize(raw, dim=1)
            alignment = torch.cat(list(objective.alignment(raw)))
            with measure("map_d2h", gpu=True, transfer_bytes=(learned.numel()+len(active))*8):
                mapped[active] = learned.cpu().numpy()
                audit["train_alignment"] = alignment.cpu().tolist()
    cosine = np.clip((initial[active] * mapped[active]).sum(1), -1., 1.)
    audit["direction_cosine"] = cosine.tolist()
    audit["angle_degrees"] = np.degrees(np.arccos(cosine)).tolist()
    if old is not None:
        delta = mapped[active] - initial[active]
        audit["old_response_mse"] = np.sum((delta @ old.second) * delta, axis=1).tolist()
        audit["old_classes"] = old.classes
        audit["old_mean_change"] = (old.means @ delta.T).tolist()
    return matched_head(stats, mapped, baseline), mapped, audit


def learn_t0(x, stats, axes, baseline, steps=20, lr=1e-3, device="cpu", alignment_weight=1.):
    """T0 probe and both continuing arms share this single optimization."""
    return learn_active(x, stats, axes, baseline, None, 0, steps, lr, device, alignment_weight)
