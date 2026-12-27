"""Read-only diagnostics. None of these functions select a model."""
import numpy as np

from utils.cer_resources import measure
from utils.cer_statistics import center_margins, relative_risk


def distribution(x):
    if not x.size:
        return None
    return dict(zip(("mean", "std", "min", "median", "max"),
                    map(float, (x.mean(), x.std(), x.min(), np.median(x), x.max()))))


def winner(logits, classes):
    if not len(classes):
        return np.full(len(logits), -1, dtype=int)
    order = np.argsort(classes)
    return np.asarray(classes)[order[np.argmax(logits[:, order], axis=1)]]


def _percent(mask):
    return 100. * float(np.mean(mask)) if len(mask) else None


def predictions(sample_ids, y, classes, scores, n_old):
    """IDs always refer to original CIFAR classes. Equal scores favor lower IDs."""
    y = np.asarray(y)
    classes = np.asarray(classes)
    if (scores.shape != (len(y), len(classes)) or not np.isfinite(scores).all()
            or len(np.unique(sample_ids)) != len(y) or len(sample_ids) != len(y)
            or not np.isin(y, classes).all()):
        raise ValueError("invalid scores or unpaired evaluation rows")
    old = np.isin(y, classes[:n_old])
    pred = winner(scores, classes)
    wrong = pred != y
    pred_old = np.isin(pred, classes[:n_old])
    kind = np.full(len(y), "ok", dtype="<U5")
    if n_old:
        kind[old & wrong & pred_old] = "OO"
        kind[old & wrong & ~pred_old] = "ON"
        kind[~old & wrong & pred_old] = "NO"
        kind[~old & wrong & ~pred_old] = "NN"
    else:
        kind[wrong] = "base"
    truth = classes[None, :] == y[:, None]
    true = scores[truth]
    rivals = np.where(truth, -np.inf, scores)
    blocked = (rivals > true[:, None]) | (
        (rivals == true[:, None]) & (classes[None, :] < y[:, None]))
    record = {"sample_id": np.asarray(sample_ids), "true_class": y, "pred_class": pred,
              "true_score": true, "top1_margin": true - rivals.max(1),
              "blocking_count": blocked.sum(1), "error_type": kind}
    summary = {"accuracy": _percent(~wrong), "n": len(y), "correct": int((~wrong).sum()),
               "class_accuracy": {str(c): _percent(~wrong[y == c]) for c in classes},
               "errors": {k: int((kind == k).sum()) for k in
                          (("OO", "ON", "NO", "NN") if n_old else ("base",))}}
    if sum(summary["errors"].values()) != int(wrong.sum()):
        raise ArithmeticError("inconsistent error partition")
    for group, mask, span in (("old", old, slice(None, n_old)),
                              ("new", ~old, slice(n_old, None))):
        if not n_old or n_old == len(classes):
            summary[group] = None
            continue
        within = winner(scores[:, span], classes[span])
        record["pred_" + group + "_only"] = within
        record["max_" + group + "_score"] = scores[:, span].max(1)
        record[group + "_blocking_count"] = blocked[:, span].sum(1)
        within_correct = within[mask] == y[mask]
        summary[group] = {"accuracy": _percent(~wrong[mask]),
                          "within": _percent(within_correct),
                          "recoverable_pp": _percent(within_correct & wrong[mask]),
                          "correct": int((~wrong[mask]).sum()), "n": int(mask.sum())}
    return record, summary


def paired(before, after):
    for key in ("sample_id", "true_class"):
        if not np.array_equal(before[key], after[key]):
            raise ValueError("pairing requires identical sample IDs, labels and order")
    prev = before["true_class"] == before["pred_class"]
    now = after["true_class"] == after["pred_class"]
    gain = int((~prev & now).sum())
    loss = int((prev & ~now).sum())
    return {"rescued": gain, "damaged": loss, "net": gain - loss, "n": len(prev),
            "delta_pp": 100. * (gain - loss) / len(prev)}


def restrict(record, mask):
    return {key: values[mask] for key, values in record.items()}


def scale_audit(head, scores, y, old_labels):
    """Distinguish logit units, intercepts, and common-coordinate slope norms."""
    cls = np.asarray(head.classes)
    old_rows = np.isin(cls, old_labels)
    old_truth = np.isin(y, old_labels)
    result = {}
    for name, selected in (("old", old_rows), ("new", ~old_rows)):
        if not selected.any():
            continue
        b = head.bias[selected]
        w = head.weight[selected]
        result[name] = {"weight_l2": distribution(np.linalg.norm(w, axis=1)),
                        "bias": distribution(b), "bias_by_row": b.tolist(),
                        "score_on_old": distribution(scores[old_truth][:, selected]),
                        "score_on_new": distribution(scores[~old_truth][:, selected])}
    for label, mask in (("old", old_truth), ("new", ~old_truth)):
        eligible = mask & np.isin(y, cls)
        if eligible.any():
            block = scores[eligible]
            pos = y[eligible, None] == cls[None, :]
            result["true_margin_" + label] = distribution(
                block[pos] - np.where(pos, -np.inf, block).max(1))
    return result


def risk_audit(old, head, axes):
    # Compose directions only for the historical moments, never for prediction.
    a = head.weight @ axes
    result = relative_risk(old, head.classes, a, head.bias)
    result["shared_support"] = len(set(head.support)) == 1
    result["shared_penalty"] = len({f["raw_penalty"] for f in head.fit}) == 1
    result["margins"] = center_margins(old, head.classes, a, head.bias)
    return result


def _geometry(e, centered):
    """RMS off-diagonal response correlation without a large M x M matrix."""
    variance = (centered ** 2).sum(1)
    good = variance > 1e-12
    normalized = centered[good] / np.sqrt(variance[good, None])
    m = len(normalized)
    gram = normalized.T @ normalized if m > e.shape[1] else normalized @ normalized.T
    offdiag = max(0., float(np.sum(gram ** 2)) - m)
    with measure("diagnostic_svd"):
        singular = np.linalg.svd(e, compute_uv=False)
    energy = singular[singular > 0] ** 2
    p = energy / energy.sum()
    threshold = max(e.shape) * np.finfo(np.float64).eps * singular[0]
    return {"support_union_size": len(e), "direction_rank": int((singular > threshold).sum()),
            "effective_rank_entropy_energy": float(np.exp(-p @ np.log(p))),
            "response_variance": distribution(variance),
            "zero_variance_count": int((~good).sum()),
            "offdiag_rms_correlation": (offdiag / (m * (m - 1))) ** .5 if m > 1 else None}


class RepresentationAudit:
    """Cache only moment computations within a phase, not per-image responses."""
    def __init__(self, stats, axes):
        vals, vec = np.linalg.eigh(stats.covariance)
        self.axes = axes
        self.centered = (axes @ vec) * np.sqrt(np.maximum(vals, 0.))
        self.cache = {}

    def geometry(self, active):
        key = tuple(sorted(active))
        if key not in self.cache:
            idx = list(key)
            self.cache[key] = _geometry(self.axes[idx], self.centered[idx])
        return self.cache[key]

    def report(self, head):
        groups = {}
        for label, support in zip(head.classes, head.support):
            groups.setdefault(tuple(sorted(support)), []).append(label)
        active = set().union(*groups)
        return {"union": self.geometry(active),
                "by_support": [{"classes": labels, **self.geometry(support)}
                               for support, labels in groups.items()]}


def concept_audit(head, records, signed, absolute, phase, n_old):
    """Aggregate dev contributions for examples of each true class, incl. errors."""
    supports = np.zeros_like(head.weight, dtype=bool)
    for row, support in enumerate(head.support):
        supports[row, list(support)] = True
    users = supports.sum(0)
    born = np.array([r["born"] for r in records])
    fresh = born == phase
    later = fresh & supports[:n_old].any(axis=0)
    effective_new = later & (np.abs(head.weight[:n_old]) > 1e-12).any(axis=0)
    denom = int(fresh.sum()) if n_old else 0
    k90, effective = [], []
    for values in absolute:
        mass = values.sum()
        if mass == 0:
            k90.append(0)
            effective.append(0.)
            continue
        p = values / mass
        k90.append(int(np.searchsorted(np.cumsum(np.sort(p)[::-1]), .9) + 1))
        effective.append(float(1 / (p @ p)))
    late_mass = absolute[:n_old, later].sum()
    old_mass = absolute[:n_old].sum()
    return {"per_class_support": supports.sum(1).tolist(),
            "shared_concepts": int((users > 1).sum()),
            "used_union": int((absolute.sum(0) > 1e-12).sum()),
            "nonzero_weights": int((np.abs(head.weight) > 1e-12).sum()),
            "positive_weights": int((head.weight > 1e-12).sum()),
            "negative_weights": int((head.weight < -1e-12).sum()),
            "mean_signed_contribution": distribution(signed[supports]),
            "k90_by_class": k90, "effective_count_by_class": effective,
            "new_terms_in_old_support": int(later.sum()),
            "new_terms_access_fraction": float(later.sum() / denom) if denom else None,
            "new_terms_effective_weight_count": int(effective_new.sum()),
            "new_terms_weight_abs_threshold": 1e-12,
            "new_terms_effective_weight_fraction": float(effective_new.sum() / denom) if denom else None,
            "new_terms_mean_signed_on_old": float(signed[:n_old, later].sum() / n_old) if n_old else None,
            "late_contribution_fraction_on_old": float(late_mass / old_mass) if old_mass else None,
            "df_excluding_intercept": [row["df_excluding_intercept"] for row in head.fit]}


def cohort_row(classes, scores, y, tasks):
    """All-class performance, and fixed birth-time candidate sets."""
    full = winner(scores, classes)
    result = {"all": [], "birth_candidates": [], "per_class": {}}
    n = 0
    for cohort in tasks:
        n += len(cohort)
        mask = np.isin(y, cohort)
        restricted = winner(scores[mask, :n], classes[:n])
        result["all"].append(_percent(full[mask] == y[mask]))
        truth = y[mask]
        result["birth_candidates"].append(_percent(restricted == truth))
        for c in cohort:
            selected = truth == c
            result["per_class"][str(c)] = {
                "all": _percent(full[mask][selected] == c),
                "birth_candidates": _percent(restricted[selected] == c)}
    return result


def class_matrices(rows):
    """Rows are phases, columns are original class IDs in arrival order."""
    labels = list(rows[-1]["per_class"])
    return {"class_ids": list(map(int, labels)),
            **{key: [[entry["per_class"][c][key] if c in entry["per_class"] else None
                      for c in labels] for entry in rows]
               for key in ("all", "birth_candidates")}}


def trajectory(rows):
    """Peak-to-current loss, diagonal BWT, and positive BWT are distinct."""
    output = {}
    for key in ("all", "birth_candidates"):
        a = [r[key] for r in rows]
        series = []
        for t in range(1, len(a)):
            change = [a[t][i] - a[i][i] for i in range(t)]
            forgetting = [max(0., max(a[j][i] for j in range(i, t)) - a[t][i])
                          for i in range(t)]
            series.append({"task": t, "forgetting_pp": float(np.mean(forgetting)),
                           "bwt_pp": float(np.mean(change)),
                           "strictly_positive_bwt": bool(np.mean(change) > 0),
                           "positive_cohort_fraction": float(np.mean(np.array(change) > 0)),
                           "bwt_per_cohort_pp": change})
        output[key] = {"matrix_percent": a, "stages": series}
    return output


def summarize(stages):
    final = len(stages) - 1
    inc = stages[1:]
    out = {"A_avg": float(np.mean([s["accuracy"] for s in stages])),
           "Last": stages[-1]["accuracy"]}
    if inc:
        out["A_inc"] = float(np.mean([s["accuracy"] for s in inc]))
        for key in ("old", "new"):
            out[key.title()] = float(np.mean([s[key]["accuracy"] for s in inc]))
            out[f"{key.title()}{final}"] = stages[-1][key]["accuracy"]
    return out


def paired_groups(before, after, classes, n_old):
    groups = {"all": paired(before, after)}
    if n_old:
        old = np.isin(before["true_class"], classes[:n_old])
        for name, mask in (("old", old), ("new", ~old)):
            groups[name] = paired(restrict(before, mask), restrict(after, mask))
    return groups


def evidence_batch(head, responses, scores, y, fresh, n_old):
    """Instantaneous contribution of this phase's words, with the head held fixed."""
    labels = np.asarray(head.classes)
    truth = labels[None, :] == y[:, None]
    rivals = winner(np.where(truth, -np.inf, scores), labels)
    z = responses[:, fresh]
    w = head.weight[:, fresh]
    result = {"rival": rivals}
    for name, target in (("true", y), ("rival", rivals)):
        indices = np.argmax(labels[None, :] == target[:, None], axis=1)
        terms = z * w[indices]
        result[name + "_signed"] = terms.sum(1)
        result[name + "_absolute"] = np.abs(terms).sum(1)
    if n_old:
        # Masking only old rows isolates use by historical classes. Masking
        # every row also measures the decision effect of new-class evidence.
        contribution = z @ w.T
        result["mask_all"] = winner(scores - contribution, labels)
        masked = scores.copy()
        masked[:, :n_old] -= contribution[:, :n_old]
        result["mask_old_rows"] = winner(masked, labels)
    return result


def evidence_report(evidence, record, classes, n_old):
    groups = {"all": np.ones(len(record["true_class"]), dtype=bool)}
    if n_old:
        old = np.isin(record["true_class"], classes[:n_old])
        groups.update(old=old, new=~old)
    result = {"contribution": {
        name: {key: distribution(evidence[key][mask])
               for key in ("true_signed", "true_absolute", "rival_signed", "rival_absolute")}
        for name, mask in groups.items()}}
    if n_old:
        for key in ("mask_all", "mask_old_rows"):
            before = dict(record, pred_class=evidence[key])
            result[key + "_to_intact_no_refit"] = paired_groups(before, record, classes, n_old)
    return result


class AlignmentAudit:
    """Whole-partition column cosine. Do not average minibatch cosines."""
    def __init__(self, active):
        self.ids = np.asarray(active, dtype=int)
        self.moments = np.zeros((2, 3, len(active)))
        self.count = [0, 0]

    def add(self, reference, adapted, is_old):
        for i, mask in enumerate((is_old, ~is_old)):
            self.count[i] += int(mask.sum())
            x = reference[mask][:, self.ids] ** 3
            y = adapted[mask][:, self.ids] ** 3
            self.moments[i] += np.stack(((x*y).sum(0), (x*x).sum(0), (y*y).sum(0)))

    def finish(self):
        values = []
        for n, (xy, xx, yy) in zip(self.count, self.moments):
            norm = np.maximum(1e-14, np.sqrt(xx)) * np.maximum(1e-14, np.sqrt(yy))
            values.append((xy / norm).tolist() if n else None)
        return {"dev_alignment_old": values[0], "dev_alignment_new": values[1]}
