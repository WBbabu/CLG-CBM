"""Post-lock dev interventions on old rows reading this stage's added columns."""
import numpy as np
import torch

from utils import cer_proxy_device as dev
from utils import cer_proxy_torch_eval as scoring


def _decision(scores, y, order, n_old):
    win = scoring._winner(scores, order)
    true = scoring._true(scores, y)
    rivals = scores.scatter(1, y[:, None], -torch.inf)
    old, wrong = y < n_old, win != y
    to_old = win < n_old
    errors = dict(OO=(old & wrong & to_old).sum(), ON=(old & ~to_old).sum(),
                  NO=(~old & to_old).sum(), NN=(~old & wrong & ~to_old).sum())
    return dict(win=win, ce=scoring._ce(scores, y), margin=true-rivals.amax(1),
                old_rival=true-rivals[:, :n_old].amax(1), errors=errors)


def _contrast(masked, intact, y, n_old):
    """Positive gains favor the intact snapshot. Error deltas are intact minus masked."""
    changes = {k: v-masked["errors"][k] for k, v in intact["errors"].items()}
    out = dict(error_delta=changes)
    for name, group in (("old", y < n_old), ("new", y >= n_old)):
        part = scoring._pair(masked["win"] == y, intact["win"] == y, group)
        part["ce_gain"] = (masked["ce"]-intact["ce"])[group].mean()
        part["margin_gain"] = (intact["margin"]-masked["margin"])[group].mean()
        # For old images this is the within-old margin. For new images it is NO.
        if name == "new" or n_old > 1:
            part["old_rival_margin_gain"] = (
                intact["old_rival"][group]-masked["old_rival"][group]).mean()
        out[name] = part
    return out


def _individual(edges, W, final_W, z, scores, win, y, labels, order, n_old, ids):
    """Mask one coefficient at a time in O(samples * (classes + edges)) space-time work."""
    fields = ["class_id", "concept_id", "weight", "final_weight", "own_mean",
              "old_rescued", "old_damaged", "new_rescued", "new_damaged",
              "old_ce_gain", "new_ce_gain"]
    if not len(edges):
        return dict(fields=fields, rows=[])
    # Only one row changes. Its opponent is the original winner or the runner-up.
    rest = scores.scatter(1, win[:, None], -torch.inf)
    second = scoring._winner(rest, order)
    log_z = scores.logsumexp(1, keepdim=True)
    # The nonwinning row has probability <= 1/2. Exclude the winning row directly
    # rather than subtracting its probability from 1 near a saturated softmax.
    other = log_z + torch.log1p(-(rest-log_z).exp())
    other.scatter_(1, win[:, None], rest.logsumexp(1, keepdim=True))
    old, ok = y[:, None] < n_old, win[:, None] == y[:, None]
    batches = []
    for chunk in edges.split(64):
        row, col = chunk.unbind(1)
        weight = W[row, col]
        contribution = z[:, col] * weight
        value = scores[:, row] - contribution
        rival = torch.where(win[:, None] == row, second[:, None], win[:, None])
        high = scores.gather(1, rival)
        wins = (value > high) | ((value == high) & (labels[row] < labels[rival]))
        own = y[:, None] == row
        masked_ok = torch.where(wins, own, rival == y[:, None])
        rescued, damaged = ok & ~masked_ok, ~ok & masked_ok
        ce_gain = torch.logaddexp(other[:, row], value) - log_z + contribution*own
        batches.append(torch.stack([
            weight, final_W[row, col], (contribution*own).sum(0)/own.sum(0),
            (rescued & old).sum(0), (damaged & old).sum(0),
            (rescued & ~old).sum(0), (damaged & ~old).sum(0),
            (ce_gain*old).sum(0)/old.sum(), (ce_gain*~old).sum(0)/(~old).sum()
        ], 1))
    values = dev.host(torch.cat(batches))
    if not np.isfinite(values).all():
        raise ValueError("nonfinite individual contribution")
    classes = dev.host(labels)
    rows = [[int(classes[i]), int(ids[j]), *v[:3].tolist(), *map(int, v[3:7]), *v[7:].tolist()]
            for (i, j), v in zip(dev.host(edges), values, strict=True)]
    return dict(fields=fields, rows=rows)


def measure(U, W, final_W, x, y, classes, n_old, active, closing=None):
    """Compare each locked checkpoint to masks of its own weights without retraining.

    The caller verifies the same ordered concepts and classes at both endpoints.
    An optional next-update closing mask restricts all measurements to those edges.
    Final membership is separate from continuous survival or a subsequent reopening.
    """
    return measure_sets(U, W, final_W, x, y, classes, n_old, active, {"one": closing})["one"]


@torch.no_grad()
def measure_sets(U, W, final_W, x, y, classes, n_old, active, selections):
    """Use one intact forward pass and one table of individual effects per locked model."""
    ids, k, start = np.asarray(active), len(classes), 10*n_old
    if (not 0 < n_old < k or len(set(classes)) != k or len(U) <= start
            or ids.shape != (len(U),) or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(ids) or (ids < 0).any()
            or any(a.ndim != 2 or a.dtype != torch.float64 or a.device != x.device
                   for a in (U, W, final_W, x))
            or W.shape != (k, len(U)) or final_W.shape != W.shape or U.shape[1] != x.shape[1]
            or y.device != x.device or y.dtype != torch.long or y.shape != (len(x),)
            or not torch.equal(y.unique(), torch.arange(k, device=x.device))):
        raise ValueError("invalid probe, classes, or evaluation data")
    weights = W[:n_old, start:]
    live = weights != 0
    masks = {}
    for key, closing in selections.items():
        if closing is not None and (
                closing.shape != weights.shape or closing.dtype != torch.bool
                or closing.device != x.device or bool((closing & ~live).any())):
            raise ValueError("closing mask must only select active old-to-added connections")
        masks[key] = live if closing is None else closing
    retained = final_W[:n_old, start:] != 0
    labels = dev.tensor(classes, x.device, torch.long)
    order = labels.argsort()
    z = x @ U.T
    scores = z @ W.T
    if not bool(torch.isfinite(scores).all() & torch.isfinite(final_W).all()):
        raise ValueError("nonfinite probe scores or final weights")
    base = _decision(scores, y, order, n_old)
    union = torch.stack(list(masks.values())).any(0)
    edges = union.nonzero()
    edges[:, 1] += start
    links = _individual(edges, W, final_W, z, scores, base["win"], y, labels, order, n_old, ids)
    # Every mask is a subset of union. Indexing by union preserves the nonzero order.
    membership = dev.host(torch.stack([*masks.values(), retained])[:, union])
    cache = {}

    def contrast(mask, bits):
        token = bits.tobytes()
        if token in cache:
            return cache[token]
        positions = np.flatnonzero(bits)
        check = base
        if len(positions):
            masked = scores.clone()
            if len(positions) == 1:
                # A single nonzero term needs no dense matrix product.
                row, col = edges[int(positions[0])].reshape(2, 1)
                masked[:, row] -= z[:, col] * W[row, col]
            else:
                masked[:, :n_old] -= z[:, start:] @ (weights * mask).T
            check = _decision(masked, y, order, n_old)
        entry = _contrast(check, base, y, n_old)
        cache[token] = dict(connections=len(positions), **entry)
        return cache[token]

    results = {}
    for i, (key, selected) in enumerate(masks.items()):
        part = membership[i]
        results[key] = dict(
            all=contrast(selected, part),
            cleared=contrast(selected & ~retained, part & ~membership[-1]),
            retained=contrast(selected & retained, part & membership[-1]),
            scope="closing_next" if selections[key] is not None else "active")
    results = scoring._finish(results)
    for i, key in enumerate(masks):
        rows = [links["rows"][j] for j in np.flatnonzero(membership[i])]
        results[key]["links"] = dict(fields=links["fields"], rows=rows)
    return results
