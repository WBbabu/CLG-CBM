"""Evaluation of a locked CER bottleneck. No training state is produced here."""
import numpy as np
import torch

from utils import cer_metrics
from utils import cer_proxy_device as dev
from utils import cer_proxy_torch_eval as scoring


ERRORS = ("OO", "ON", "NO", "NN")


def _concepts(z, W, scores, context, pred, active, records, task, diagnostics, inherited):
    """Class-conditional contributions and zero-response interventions without refitting."""
    _, y, _, classes, order, n_old, _ = context
    ids = np.asarray(active)
    if (ids.shape != (z.shape[1],) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or (ids < 0).any() or (ids >= len(records)).any()
            or any(records[j]["id"] != j or not 0 <= records[j]["born"] <= task for j in ids)):
        raise ValueError("invalid or future named concept")
    arrival = dev.tensor([records[j]["born"] == task for j in ids], z.device, torch.bool)
    connected = W != 0
    used = connected.any(0)
    data = dict(n=len(ids), effective=used.sum(), connections=connected.sum(),
                empty_rows=(~connected.any(1)).sum(), born_now=arrival.sum(),
                effective_born_now=(arrival & used).sum())
    if n_old:
        # Only words first released now, not previously available words selected now.
        drop = (z * arrival) @ W.T
        data["born_now_mask_to_intact"] = scoring._masked(scores, drop, context, pred)
        if inherited is not None:
            if not 0 < inherited < len(ids) or bool(arrival[:inherited].any()):
                raise ValueError("invalid inherited vocabulary prefix")
            old, new = connected[:n_old].any(0), connected[n_old:].any(0)
            added = torch.arange(len(ids), device=z.device) >= inherited
            data["readout"] = dict(added=added.sum(), old_added=(old & added).sum(),
                                    new_added=(new & added).sum(), shared_added=(old & new & added).sum(),
                                    old_born=(old & arrival).sum(), shared_born=(old & new & arrival).sum(),
                                    old_connections=connected[:n_old, inherited:].sum())
            if diagnostics:
                data["added_mask_to_intact"] = scoring._masked(scores, (z * added) @ W.T, context, pred)
    if diagnostics:
        win = scoring._winner(scores, order)
        terms = W[win] * z
        slot = terms.abs().argmax(1, keepdim=True)
        signed = terms.gather(1, slot).flatten()
        concept = dev.tensor(ids, z.device, torch.long)[slot.flatten()]
        pred.update(scores=scores, strongest_id=concept.masked_fill(signed == 0, -1),
                    strongest_contribution=signed)

    # Use the true row for each class, including its misclassified samples.
    groups = (y[:, None] == torch.arange(len(classes), device=z.device)).double().T
    groups = groups / groups.sum(1, keepdim=True)
    magnitude = (groups @ z.abs()) * W.abs()
    signed = (groups @ z) * W
    slot = magnitude.argmax(1, keepdim=True)
    rows = dev.host(torch.cat((slot.double(), magnitude.gather(1, slot), signed.gather(1, slot)), 1))
    data["strongest_by_class"] = {}
    for c, (index, amount, mean) in zip(classes, rows):
        j = int(ids[int(index)])
        data["strongest_by_class"][str(c)] = (
            dict(id=j, text=records[j]["text"], mean_abs=float(amount), mean_signed=float(mean))
            if amount > 0 else None)
    return data


@torch.no_grad()
def evaluate(U, W, x, y, sample_ids, classes, n_old, *, tasks, active, records, diagnostics=False,
             inherited=None):
    """Return a JSON report and test-only prediction arrays in the original sample order.

    y contains row indices in the seen prefix. Saved labels and tie-breaking use original IDs.
    The sole model prediction is the global winner over all seen rows. Group restrictions
    below are evaluation-only diagnostics, never task-conditioned predictions.
    """
    classes = list(map(int, classes))
    ids = np.asarray(sample_ids)
    sizes = list(map(len, tasks))
    k = len(classes)
    if (not sizes or min(sizes) < 1 or n_old != sum(sizes[:-1]) or k < 2
            or [c for task in tasks for c in task] != classes or len(set(classes)) != k
            or ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or any(m.ndim != 2 or m.dtype != torch.float64 or m.device != x.device for m in (U, W, x))
            or W.shape != (k, len(U)) or not len(U) or x.shape != (len(ids), U.shape[1])
            or y.shape != (len(ids),) or y.dtype != torch.long or y.device != x.device
            or not torch.equal(y.unique(), torch.arange(k, device=x.device))):
        raise ValueError("invalid evaluation labels, cohort, or model")

    z = x @ U.T
    scores = z @ W.T
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("nonfinite test scores")

    # Only after computing global scores, group old rows before new rows for reporting.
    order = torch.argsort(y, stable=True)
    restore = order.argsort()
    y, z, scores = y[order], z[order], scores[order]
    labels = dev.tensor(classes, x.device, torch.long)
    cut = int((y < n_old).sum())
    context = (ids[dev.host(order)], y, labels, classes, labels.argsort(), n_old, cut)
    pred, info = scoring._predict(scores, context)
    info.update(task=len(tasks)-1, classes=classes, n_old=int(n_old), test_ce=pred["ce"].mean())
    if not n_old:
        info["new_ce"] = None
    info["concepts"] = _concepts(z, W, scores, context, pred, active, records, len(tasks)-1,
                                 diagnostics, inherited)

    ends = dev.tensor(np.cumsum(sizes), x.device, torch.long)
    born = (y[:, None] >= ends).sum(1)
    future = torch.arange(k, device=x.device) >= ends[born, None]
    fixed = scoring._winner(scores.masked_fill(future, -torch.inf), context[4]) == y
    pred["fixed_correct"] = fixed
    group = born[:, None] == torch.arange(len(sizes), device=x.device)

    def row(ok):
        return list((100.*(group & ok[:, None]).sum(0).double()/group.sum(0)).unbind())

    info["cohort"] = dict(all=row(pred["error_type"] == 0), birth_candidates=row(fixed))
    report = scoring._finish(info)
    arrays = {name: dev.host(value[restore]) for name, value in pred.items() if name != "sample_id"}
    arrays["sample_id"] = ids
    arrays["error_type"] = scoring.KINDS[arrays["error_type"]]
    if sum(report["errors"].values()) != len(ids)-report["correct"]:
        raise ArithmeticError("test error partition mismatch")
    return report, arrays


def _history(reports, predictions):
    """Compare each old sample to this run's own prediction when its class arrived."""
    previous, births, history = [], {}, []
    for t, (report, pred) in enumerate(zip(reports, predictions, strict=True)):
        ids, truth, now = (pred[k] for k in ("sample_id", "true_class", "pred_class"))
        classes = report["classes"]
        old = np.isin(truth, previous)
        if (report["task"] != t or report["n_old"] != len(previous)
                or classes[:len(previous)] != previous or len(classes) <= len(previous)
                or len(ids) != report["n"] or len(np.unique(ids)) != len(ids)
                or set(truth) != set(classes) or not np.isin(now, classes).all()
                or set(ids[old]) != births.keys() or any(i in births for i in ids[~old])
                or any(births[i][0] != c for i, c in zip(ids[old], truth[old]))
                or int((now == truth).sum()) != report["correct"]):
            raise ValueError("test cohort, label or prefix changed across stages")
        if t:
            start = np.array([births[i][1] for i in ids[old]])
            final = now[old] == truth[old]
            fixed = pred["fixed_correct"][old]
            recovered = int((~start & final).sum())
            damaged = int((start & ~final).sum())
            if recovered-damaged != report["old"]["correct"]-int(start.sum()):
                raise ArithmeticError("inconsistent birth partition")
            n = len(start)
            right = int(start.sum())
            a, f = 100.*right/n, 100.*float(fixed.mean())
            history.append(dict(n=n, birth_correct=right, birth_error=n-right,
                                recovered=recovered, damaged=damaged, retained=right-damaged,
                                net=recovered-damaged,
                                recovery_rate=100.*recovered/(n-right) if right < n else None,
                                damage_rate=100.*damaged/right if right else None,
                                A_birth=a, A_fixed=f, F_fixed=a-f, L_long=f-report["old"]["accuracy"]))
        else:
            history.append(None)
        births.update((i, (c, bool(c == p))) for i, c, p in zip(ids[~old], truth[~old], now[~old]))
        previous = classes
    return history


def summarize(reports, predictions):
    """Percent metrics with equal stage weighting. T0 is excluded from incremental totals."""
    if not reports:
        raise ValueError("empty trajectory")
    history = _history(reports, predictions)
    trend = cer_metrics.trajectory([r["cohort"] for r in reports])
    matrix = [row + [None]*(len(reports)-len(row)) for row in trend["all"]["matrix_percent"]]
    inc = reports[1:]
    last = trend["all"]["stages"][-1] if inc else None
    result = dict(A_inc=None, Old=None, New=None, history=history, accuracy_matrix=matrix,
                  trajectory=trend, Forgetting=last["forgetting_pp"] if inc else None,
                  BWT=last["bwt_pp"] if inc else None)
    result.update(cer_metrics.summarize(reports))
    for group in ("old", "new"):
        result[group.title()+"_within"] = (
            float(np.mean([r[group]["within"] for r in inc])) if inc else None)
    for key in ERRORS:
        result[key] = sum(r["errors"][key] for r in inc)
    for key in ("correct", "n"):
        result["new_"+key] = sum(r["new"][key] for r in inc)
    return result


def per_task(reports, summary):
    """Flat rows for CSV, retaining nulls for quantities not defined at T0."""
    rows = []
    for t, r in enumerate(reports):
        tr = summary["trajectory"]["all"]["stages"][t-1] if t else None
        h = summary["history"][t]
        c = r["concepts"]
        row = dict(task=t, accuracy=r["accuracy"], A_avg=float(np.mean([s["accuracy"] for s in reports[:t+1]])),
                   Last=r["accuracy"], Forgetting=tr["forgetting_pp"] if t else None,
                   BWT=tr["bwt_pp"] if t else None, concepts=c["n"], effective_concepts=c["effective"],
                   connections=c["connections"])
        for group in ("old", "new"):
            row[group] = r[group]["accuracy"] if t else None
            row[group+"_within"] = r[group]["within"] if t else None
        row.update({key: r["errors"][key] if t else None for key in ERRORS})
        row.update({key: h[key] if t else None for key in ("recovered", "damaged", "net")})
        for key in ("added", "old_added", "new_added", "shared_added", "old_born",
                    "shared_born", "old_connections"):
            row[key] = c["readout"][key] if "readout" in c else None
        rows.append(row)
    return rows
