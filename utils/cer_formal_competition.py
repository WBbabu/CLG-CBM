"""Birth-time competition. Only the current training confusion table crosses into evaluation."""
import numpy as np
import torch

from utils import cer_proxy_device as dev
from utils.cer_proxy_torch_eval import _winner


@torch.no_grad()
def training_counts(U, W, x, y, classes, n_old):
    """Current true rows by all seen predictions, including the correct diagonal."""
    classes = list(map(int, classes))
    k = len(classes)
    if (not 0 <= n_old < k or len(set(classes)) != k or y.shape != (len(x),)
            or y.dtype != torch.long or y.device != x.device
            or W.shape != (k, len(U)) or U.shape != (len(U), x.shape[1])
            or any(a.dtype != torch.float64 or a.device != x.device for a in (U, W, x))
            or not torch.equal(y.unique(), torch.arange(n_old, k, device=x.device))):
        raise ValueError("expected only current training rows")
    scores = (x @ U.T) @ W.T
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("nonfinite training scores")
    win = _winner(scores, dev.tensor(classes, x.device, torch.long).argsort())
    idx = torch.arange(k, device=x.device)
    # Exact integer sums in FP64, without scatter atomics or per-image transfers.
    table = (y[:, None] == idx[n_old:]).double().T @ (win[:, None] == idx).double()
    return dict(classes=classes, arriving=classes[n_old:], counts=dev.host(table.long()).tolist())


TRACK_FIELDS = ("sample_id", "birth", "task", "true_class", "birth_rival", "previous_pred",
                "pred_class", "state", "continuous_same", "first_repair_task", "repair",
                "relapse", "wrong_after_repair")


def _tally(rows):
    """Partition post-birth outcomes. Flags overlap and must not be added to the states."""
    states = {key: 0 for key in ("recovered", "OO_same", "OO_other_birth", "OO_later", "ON")}
    flags = dict(continuous_same=0, repair=0, relapse=0, wrong_after_repair=0)
    for row in rows:
        states[row["state"]] += 1
        for key in flags:
            flags[key] += int(row[key])
    return dict(n=sum(states.values()), **states, **flags,
                OO=states["OO_same"] + states["OO_other_birth"] + states["OO_later"])


def _rate(num, den):
    return int(num) / int(den) if den else None


def _forecast(train, observed, labels):
    """Predict the rival conditional on an error. No support means abstention, counted as a miss."""
    supported = train > 0
    actual = observed > 0
    errors = int(observed.sum())
    hits = int(observed[supported].sum())
    # A comparison independent of the target row. Remove counts from its own
    # training class and exclude its true ID from the baseline's rivals.
    popular = train.sum(axis=0, keepdims=True) - train
    diagonal = np.arange(len(labels)-len(train), len(labels))
    popular[np.arange(len(train)), diagonal] = 0

    def top(scores, k):
        # Descending positive counts, then ascending original class ID.
        order = np.lexsort((np.broadcast_to(labels, scores.shape), -scores), axis=1)[:, :k]
        mask = np.zeros_like(supported)
        np.put_along_axis(mask, order, True, axis=1)
        return mask & (scores > 0)

    specific, prior = top(train, 1), top(popular, 1)
    shared = specific.any(1) & prior.any(1)
    common_errors = int(observed[shared].sum())
    overlap = int((actual & supported).sum())
    return dict(train_errors=int(train.sum()), errors=errors, covered_errors=hits,
                coverage=_rate(hits, errors), train_pairs=int(supported.sum()),
                observed_pairs=int(actual.sum()), matched_pairs=overlap,
                pair_precision=_rate(overlap, supported.sum()), pair_recall=_rate(overlap, actual.sum()),
                empty_train_rows=int((~supported.any(1)).sum()),
                empty_row_errors=int(observed[~supported.any(1)].sum()),
                support={str(s): dict(pairs=int((train >= s).sum()),
                                      errors=int(observed[train >= s].sum())) for s in (1, 5, 10)},
                top1=_rate(observed[specific].sum(), errors),
                top3=_rate(observed[top(train, 3)].sum(), errors),
                frequency_top1=_rate(observed[prior].sum(), errors),
                paired_errors=common_errors,
                paired_top1=_rate(observed[shared][specific[shared]].sum(), common_errors),
                paired_frequency_top1=_rate(observed[shared][prior[shared]].sum(), common_errors))


def _transfer(birth, report, archive, born, final):
    """Use only rival counts at birth. Later unseen rivals are explicit out-of-support misses."""
    labels = report["classes"]
    h = report["n_old"]
    table = np.asarray(archive["counts"])
    if (archive["classes"] != labels or archive["arriving"] != labels[h:]
            or table.shape != (len(labels)-h, len(labels)) or table.dtype.kind not in "iu"
            or (table < 0).any() or table.max().item() > np.iinfo(np.int64).max // table.size
            or (table.sum(1) == 0).any()):
        raise ValueError("training confusion table does not match this birth")
    # Convert before negating for descending ranks or summing across source rows.
    train = table.astype(np.int64, copy=True)
    train[np.arange(len(train)), np.arange(h, len(labels))] = 0
    indices = {c: i for i, c in enumerate(labels)}
    current, end, persistent = (np.zeros_like(train) for _ in range(3))
    future = 0
    for sid, (c, d) in born.items():
        i = indices[c]-h
        if d != c:
            current[i, indices[d]] += 1
        if final is None:
            continue
        last = final[sid][1]
        if last not in indices:
            future += 1
        elif last != c:
            end[i, indices[last]] += 1
            if last == d:
                persistent[i, indices[last]] += 1

    out = dict(birth=birth, birth_all=_forecast(train, current, labels))
    if h:
        # Conditional NO prediction only ranks competitors already old at birth.
        old = train.copy()
        old[:, h:] = 0
        no = current.copy()
        no[:, h:] = 0
        out["birth_NO"] = _forecast(old, no, labels)
    if final is not None:
        out["final_seen"] = _forecast(train, end, labels)
        out["final_same"] = _forecast(train, persistent, labels)
        out["final_unseen_errors"] = future
        out["final_coverage"] = _rate(out["final_seen"]["covered_errors"], end.sum()+future)
    return out


def analyze(reports, predictions, counts=None):
    """Join locked evaluations by sample ID. Last-task birth NO has no follow-up."""
    if not reports or (counts is not None and len(counts) != len(reports)):
        raise ValueError("missing competition stages")
    previous, samples, births = [], [], []
    for t, (report, pred) in enumerate(zip(reports, predictions, strict=True)):
        labels = report["classes"]
        ids, y, win = (np.asarray(pred[k]) for k in ("sample_id", "true_class", "pred_class"))
        if (report["task"] != t or report["n_old"] != len(previous)
                or labels[:len(previous)] != previous or len(labels) <= len(previous)
                or len(set(labels)) != len(labels) or any(a.ndim != 1 or a.dtype.kind not in "iu"
                                                        for a in (ids, y, win))
                or len(np.unique(ids)) != len(ids) or set(y) != set(labels)
                or not np.isin(win, labels).all()):
            raise ValueError("invalid competition class prefix or evaluation IDs")
        stage = {int(i): (int(c), int(d)) for i, c, d in zip(ids, y, win, strict=True)}
        old = set(previous)
        carried = {i: c for i, (c, _) in stage.items() if c in old}
        if t and carried != {i: c for i, (c, _) in samples[-1].items()}:
            raise ValueError("evaluation IDs or labels drifted")
        samples.append(stage)
        births.append({i: pair for i, pair in stage.items() if pair[0] not in old})
        previous = labels

    rows, transfer = [], []
    last = len(samples)-1
    for b, born in enumerate(births):
        report = reports[b]
        labels = report["classes"]
        old = set(labels[:report["n_old"]])
        if counts is not None:
            transfer.append(_transfer(b, report, counts[b], born, samples[-1] if b < last else None))
        for sid, (c, d) in sorted(born.items()):
            if d not in old:
                continue
            prev, first, continuous = None, None, True
            for t in range(b, last+1):
                p = samples[t][sid][1]
                if t == b:
                    state = "NO"
                elif p == c:
                    state = "recovered"
                    if first is None:
                        first = t
                elif p == d:
                    state = "OO_same"
                elif p not in reports[t-1]["classes"]:
                    state = "ON"
                elif p in labels:
                    state = "OO_other_birth"
                else:
                    state = "OO_later"
                continuous = continuous and p == d
                rows.append(dict(sample_id=sid, birth=b, task=t, true_class=c, birth_rival=d,
                                 previous_pred=prev, pred_class=p, state=state,
                                 continuous_same=continuous, first_repair_task=first,
                                 repair=prev != c and p == c, relapse=prev == c and p != c,
                                 wrong_after_repair=first is not None and p != c))
                prev = p

    post = [r for r in rows if r["task"] > r["birth"]]
    final = [r for r in post if r["task"] == last]
    return dict(no_born=len(rows)-len(post), no_censored=sum(r["birth"] == last for r in rows),
                no_final=_tally(final),
                no_by_task=[dict(task=t, **_tally(r for r in post if r["task"] == t))
                            for t in range(1, last+1)],
                no_by_birth=[dict(birth=b, **_tally(r for r in final if r["birth"] == b))
                             for b in range(1, last)], transfer=transfer), rows
