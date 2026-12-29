"""Evaluation-only paired diagnostics. No support selection or head solving here."""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from utils import cer_metrics as metrics
from utils.cer_snapshot import read, protocol, read_arrays
from utils.cer_four_io import ARMS, digest, prepare_output, save


def contrasts(values):
    a, b, c, d = (values[k] for k in ARMS)
    return dict(support_ridge=c-a, support_joint=d-b, joint_original=b-a,
                joint_rebuilt=d-c, support_effect=(c-a+d-b)/2,
                joint_effect=(b-a+d-c)/2, interaction=d-c-b+a, overall=d-a)


def verify_locked(root, tasks):
    manifest = read(root/"locked.json")
    if manifest["locked"] is not True or len(manifest["stages"]) != len(tasks):
        raise ValueError("incomplete head lock")
    for t, entry in enumerate(manifest["stages"]):
        if (entry["t"] != t or entry["classes"] != sum(tasks[:t+1], [])
                or entry["sha256"] != digest(root/f"T{t}"/"heads.npz")):
            raise ValueError("head lock mismatch")
    return manifest


def history(birth, final, fixed, old, incremental, birth00):
    def percent(mask):
        return float(100*mask.mean()) if mask.size else None

    def recovery(start):
        return dict(recovered=int((~start & final).sum()), damaged=int((start & ~final).sum()),
                    net=int(final.sum()-start.sum()), recovery_rate=percent(final[~start]),
                    damage_rate=percent(~final[start]))
    a = percent(birth)
    f = percent(fixed)
    return dict(A_birth=a, A_inc_birth=percent(birth[incremental]), A_fixed=f, F_fixed=a-f,
                L_long=f-old, own=recovery(birth), reference=recovery(birth00))


def birth_partition(pair, before, after):
    """The two strata are defined once by R00 at each sample's birth."""
    def size_and_net(key):
        part = pair[key]
        return (0, 0) if part is None else (part["n"], part["net"])

    n_error, repair = size_and_net("birth_error")
    n_correct, retention = size_and_net("birth_correct")
    total = pair["old"]["net"]
    ref0 = before["history"]["reference"]
    ref1 = after["history"]["reference"]
    if (n_error+n_correct != pair["old"]["n"]
            or repair+retention != total
            or repair != ref1["recovered"]-ref0["recovered"]
            or retention != ref0["damaged"]-ref1["damaged"]
            or total != after["old"]["correct"]-before["old"]["correct"]
            or total != ref1["net"]-ref0["net"]):
        raise ArithmeticError("inconsistent fixed birth partition")
    return dict(birth_error_n=n_error, birth_correct_n=n_correct,
                birth_error_net=repair, birth_correct_net=retention, old_net=total)


def support_changes(model):
    """Only replacement of IDs creates a structural opportunity for R10."""
    def canonical(key):
        ids = model[key+"_ids"]
        order = np.argsort(ids, axis=1)
        return (np.take_along_axis(ids, order, axis=1),
                np.take_along_axis(model[key+"_w"], order, axis=1))

    ids0, w0 = canonical("R00")
    ids1, w1 = canonical("R10")
    changed = (ids0 != ids1).any(axis=1)
    # Refit noise on identical supports cannot enlarge the opportunity set.
    for left, right in ((w0, w1), (model["R00_b"], model["R10_b"])):
        np.testing.assert_allclose(left[~changed], right[~changed], rtol=1e-8, atol=1e-10,
                                   equal_nan=False, err_msg="same-support ridge mismatch")
    return changed


def check_cohort(sample, truth, old, previous):
    if (set(sample[old]) != previous.keys() or any(k in previous for k in sample[~old])
            or any(previous[k][0] != y for k, y in zip(sample[old], truth[old]))):
        raise ValueError("dev sample cohort or class changed since birth")


def new_requirement(total, base_correct):
    """Strictly above 77.300% and at least 40 more correct predictions."""
    return max(773*total//1000 + 1, base_correct+40)


def reachable(record, scores, classes, changed):
    labels = np.asarray(classes)
    true = record["true_class"]
    correct = record["pred_class"] == true
    win = record["true_score"][:, None]
    blocks = (scores > win) | ((scores == win) & (labels < true[:, None]))
    return ~correct & (np.isin(true, labels[changed]) | ~blocks[:, ~changed].any(axis=1))


def evidence(scores, z, center, w, ids, later, classes, n, record, reference, birth_correct):
    """Counterfactuals are scored with frozen heads, including all competing rows."""
    y = record["true_class"]
    old = np.isin(y, classes[:n])
    fixed = record["pred_class"] == y
    initial_error = old & ~birth_correct
    recovered = initial_error & fixed & (reference["pred_class"] != y)
    active = np.zeros_like(w, bool)
    np.put_along_axis(active, ids, later, axis=1)
    active[n:] = False
    selected = np.flatnonzero(active.any(axis=0))
    centered = z - center
    def effect(masked):
        predicted = metrics.winner(masked, classes)
        before = predicted == y
        result = metrics.paired_groups(dict(record, pred_class=predicted), record, classes, n)
        result["old_birth_error_net"] = int(fixed[initial_error].sum()-before[initial_error].sum())
        result["lost_recoveries"] = int((recovered & ~before).sum())
        return result

    total = effect(scores - centered[:, selected] @ (w[:, selected]*active[:, selected]).T)
    all_rows = effect(scores - centered[:, selected] @ w[:, selected].T)
    by_id = {}
    for k in selected:
        owners = np.flatnonzero(active[:, k])
        old_weights = w[:, k] * active[:, k]
        old_link = effect(scores - centered[:, k, None]*old_weights)
        global_effect = effect(scores - centered[:, k, None]*w[:, k])
        new_owners = np.flatnonzero(np.any(ids[n:] == k, axis=1)) + n
        new_weights = np.zeros(len(w))
        new_weights[n:] = w[n:, k]
        new_link = effect(scores - centered[:, k, None]*new_weights)
        single = {}
        for i in owners:
            masked = scores.copy()
            masked[:, i] -= centered[:, k]*w[i, k]
            single[int(classes[i])] = effect(masked)
        by_id[int(k)] = dict(old_links=old_link, global_mask=global_effect, new_links=new_link,
                             per_old_owner=single, new_owners=classes[new_owners],
                             shared=bool(len(new_owners)),
                             dual_evidence=bool(len(new_owners) and old_link["lost_recoveries"]
                                                and old_link["old_birth_error_net"] > 0
                                                and new_link["new"]["net"] > 0))
    return dict(all_late_old_links=total, all_late_global=all_rows, by_id=by_id)


def evaluate_stage(model, x, sample, truth, tasks, reference, births, folder):
    """x is an evaluation-side feature matrix, in the exact P1C sample order."""
    t = len(tasks)-1
    classes = model["classes"]
    n = len(classes)-len(tasks[-1])
    if (not np.array_equal(classes, sum(tasks, [])) or not np.isfinite(x).all()
            or len(set(sample)) != len(sample)):
        raise ValueError("unaligned dev input")
    chosen = np.union1d(model["R00_ids"], model["R10_ids"])
    axes = model["axes"][chosen]
    z = x @ axes.T
    center = model["mean"] @ axes.T
    reports, records, scores, cohorts = {}, {}, {}, {}
    old = np.isin(truth, classes[:n])
    fresh = ~old
    check_cohort(sample, truth, old, births["R00"])
    origin = np.array([births["R00"][int(k)][1] if seen else False
                       for k, seen in zip(sample, old)])
    for arm in ARMS:
        support = model[arm+"_ids"]
        ids = np.searchsorted(chosen, support)
        weight = model[arm+"_w"]
        w = np.zeros((len(classes), len(chosen)))
        np.put_along_axis(w, ids, weight, axis=1)
        # Explicit concept bottleneck is the only prediction path.
        scores[arm] = z @ w.T + model[arm+"_b"]
        if not np.isfinite(scores[arm]).all():
            raise ArithmeticError("nonfinite dev scores")
        rec, report = metrics.predictions(sample, truth, classes, scores[arm], n)
        if arm == "R00":
            np.testing.assert_allclose(scores[arm], reference["scores"], rtol=1e-8, atol=1e-10)
            for key in ("sample_id", "true_class", "pred_class"):
                np.testing.assert_array_equal(rec[key], reference[key])
        records[arm] = rec
        reports[arm] = report
        cohorts[arm] = metrics.cohort_row(classes, scores[arm], truth, tasks)
        for j in np.flatnonzero(fresh):
            births[arm][int(sample[j])] = (int(truth[j]), bool(rec["pred_class"][j] == truth[j]))
        fixed = np.empty(len(truth), bool)
        for b, task in enumerate(tasks):
            span = np.isin(truth, task)
            count = sum(map(len, tasks[:b+1]))
            fixed[span] = metrics.winner(scores[arm][span, :count], classes[:count]) == truth[span]
        np.savez_compressed(folder/f"{arm}.npz", **rec, scores=scores[arm], fixed_correct=fixed)
        if not t:
            continue
        for kind, count in report["errors"].items():
            group = "old" if kind[0] == "O" else "new"
            report[kind+"_rate"] = 100*count/report[group]["n"]
        no = rec["error_type"] == "NO"
        report["NO_within_correct"] = int((no & (rec["pred_new_only"] == truth)).sum())
        report["NO_multi_old_blockers"] = int((no & (rec["old_blocking_count"] > 1)).sum())
        for name in ("old", "new"):
            g = report[name]
            g["gap"] = g["within"]-g["accuracy"]
        prior = np.array([births[arm][int(k)][1] for k in sample[old]])
        report["history"] = history(prior, rec["pred_class"][old] == truth[old],
                                    fixed[old], report["old"]["accuracy"],
                                    ~np.isin(truth[old], tasks[0]), origin[old])
        report["birth_confusion"] = [[int((np.isin(truth, a) & np.isin(rec["pred_class"], b) &
                                            (rec["pred_class"] != truth)).sum())
                                      for b in tasks] for a in tasks]
        late = model["born"][support] > model["birth"][:, None]
        signed = np.stack([z[truth == c][:, ids[i]].mean(0)*weight[i]
                           for i, c in enumerate(classes)])
        absolute = np.stack([np.abs(z[truth == c][:, ids[i]]*weight[i]).mean(0)
                             for i, c in enumerate(classes)])
        np.savez_compressed(folder/f"{arm}_terms.npz", ids=support, signed=signed,
                            absolute=absolute, late=late, effective=abs(weight) > 1e-12)
        interventions = evidence(scores[arm], z, center, w, ids, late, classes, n,
                                 rec, records["R00"], origin)
        interventions["by_id"] = {int(chosen[k]): data for k, data in interventions["by_id"].items()}
        for term, audit in interventions["by_id"].items():
            audit["R00_new_owners"] = classes[n:][(model["R00_ids"][n:] == term).any(axis=1)]
            audit["already_in_new_support"] = bool(len(audit["R00_new_owners"]))
        save(folder/f"{arm}_interventions.json", interventions)
    pairs = {}
    for source, dest in combinations(ARMS, 2):
        result = metrics.paired_groups(records[source], records[dest], classes, n)
        result["class_delta"] = [reports[dest]["class_accuracy"][str(c)]
                                 - reports[source]["class_accuracy"][str(c)] for c in classes]
        delta = np.asarray(result["class_delta"])
        result.update(p10=np.percentile(delta, 10), worst=delta.min(),
                      worst_classes=classes[delta == delta.min()],
                      gained_classes=classes[delta > 0], damaged_classes=classes[delta < 0])
        result["cohorts"] = [metrics.paired(metrics.restrict(records[source], np.isin(truth, task)),
                                            metrics.restrict(records[dest], np.isin(truth, task)))
                             for task in tasks]
        result["worst_birth_delta"] = min(row["delta_pp"] for row in result["cohorts"])
        if t:
            for name, span in (("old", slice(None, n)), ("new", slice(n, None))):
                result[name]["p10"] = np.percentile(result["class_delta"][span], 10)
                mask = np.isin(truth, classes[span])
                flip = records[source]["pred_class"] != records[dest]["pred_class"]
                result[name]["flips"] = int((mask & flip).sum())
            for name, mask in (("OO", records[source]["error_type"] == "OO"),
                               ("T0", np.isin(truth, tasks[0])),
                               ("birth_error", old & ~origin),
                               ("birth_correct", old & origin)):
                result[name] = (metrics.paired(metrics.restrict(records[source], mask),
                                               metrics.restrict(records[dest], mask))
                                if mask.any() else None)
            result["fixed_birth"] = birth_partition(result, reports[source], reports[dest])
            if source == "R00":
                reports[dest]["history"]["paired_vs_R00"] = result["fixed_birth"]
        if t and (source, dest) in (("R00", "R10"), ("R01", "R11")):
            gain = model["gain"]
            result["gain_spearman"] = (float(spearmanr(gain, delta)[0])
                                       if np.ptp(gain) and np.ptp(delta) else None)
            result["gain_bins"] = [dict(mean_gain=gain[idx].mean(), mean_delta=delta[idx].mean())
                                   for idx in np.array_split(np.argsort(gain, kind="stable"), min(4, len(gain)))]
        pairs[dest+"-"+source] = result
    if t:
        changed = support_changes(model)
        possible = reachable(records["R00"], scores["R00"], classes, changed)
        rescued = fresh & (records["R00"]["pred_class"] != truth) & (records["R10"]["pred_class"] == truth)
        pairs["R10-R00"].update(changed_rows=classes[changed],
                                new_reachable=int((possible & fresh).sum()),
                                new_rescued_outside_bound=int((rescued & ~possible).sum()))
    save(folder/"paired.json", pairs)
    save(folder/"reports.json", reports)
    return reports, cohorts, pairs


def summarize(stages):
    outputs = {}
    for arm in ARMS:
        rows = [r[arm] for r in stages]
        values = metrics.summarize(rows)
        for group in ("old", "new"):
            for key in ("within", "gap"):
                values[group.title()+"_"+key] = np.mean([r[group][key] for r in rows[1:]])
        for kind in ("OO", "ON", "NO", "NN"):
            values[kind] = sum(r["errors"][kind] for r in rows[1:])
        for key in ("A_birth", "A_inc_birth", "A_fixed", "F_fixed", "L_long"):
            values[key] = rows[-1]["history"][key]
        values["new_correct"] = sum(r["new"]["correct"] for r in rows[1:])
        outputs[arm] = values
    effects = {key: contrasts({a: outputs[a][key] for a in ARMS}) for key in outputs["R00"]
               if all(outputs[a][key] is not None for a in ARMS)}
    base = outputs["R00"]
    checks = {}
    required = new_requirement(sum(r["R00"]["new"]["n"] for r in stages[1:]), base["new_correct"])
    for arm in ARMS[1:]:
        v = outputs[arm]
        fixed = stages[-1][arm]["history"]["paired_vs_R00"]
        checks[arm] = dict(accuracy=v["A_avg"] > base["A_avg"] and v["Old"] >= base["Old"]
                           and v["new_correct"] >= required
                           and v["Last"] >= 75.4,
                           errors=v["OO"] < base["OO"] and v["NO"] < base["NO"]
                           and v["ON"] <= base["ON"] and v["NN"] <= base["NN"],
                           history=fixed["birth_error_net"] > 0,
                           retention_improved=fixed["birth_correct_net"] > 0,
                           old_total_improved=fixed["old_net"] > 0)
        checks[arm]["dev_performance_pass"] = checks[arm]["accuracy"] and checks[arm]["errors"]
        checks[arm]["new_mechanism"] = (v["NO"] < base["NO"] and v["New_gap"] < base["New_gap"]
                                          and v["New_within"] >= base["New_within"])
        checks[arm]["old_mechanism"] = (v["OO"] < base["OO"] and v["Old_within"] > base["Old_within"]
                                          and v["A_fixed"] > base["A_fixed"]
                                          and checks[arm]["old_total_improved"]
                                          and checks[arm]["history"])
    # Always preserve raw metric deltas. The oriented copy uses positive = better.
    losses = {"OO", "ON", "NO", "NN", "F_fixed", "L_long", "Old_gap", "New_gap"}
    oriented = {key: {k: -v if key in losses else v for k, v in row.items()}
                for key, row in effects.items()}
    return dict(outputs=outputs, effects=effects, benefit_effects=oriented,
                final_history={arm: stages[-1][arm]["history"] for arm in ARMS},
                new_correct_required=required, new_net_required=required-base["new_correct"],
                dev=checks, semantic_review=None)


def dev_batches(args, tasks):
    from utils.cer_stream import CifarDevStream, LocalCLIP
    batch = read(args.p1c/"effective_config.json")["metadata"]["batch_size"]
    stream = CifarDevStream(args.data_root, Path(__file__).resolve().parents[1]/"data/cifar100",
                            batch, 1993, sizes=tuple(map(len, tasks)))
    if [list(row) for row in stream.tasks] != tasks:
        raise ValueError("dev stream class order mismatch")
    encoder = LocalCLIP(args.checkpoint, args.device, batch)
    # Reproduce P1C batch boundaries, including the last partial batch of each task.
    for t in range(len(tasks)):
        rows = [(encoder.images(images), ids, y)
                for ids, images, y in stream.batches(t, True)]
        yield tuple(np.concatenate(part) for part in zip(*rows))


def evaluate_locked_heads(args):
    tasks = protocol(args.p1c)
    manifest = verify_locked(args.locked, tasks)
    prepare_output(args.output, args.locked, args.p1c, args.data_root)
    births = {arm: {} for arm in ARMS}
    stages, cohorts, comparisons = [], [], []
    keys = ("sample_id", "true_class", "pred_class", "scores")
    for t, (x, ids, y) in enumerate(dev_batches(args, tasks)):
        folder = args.output/f"T{t}"
        folder.mkdir()
        file = args.locked/f"T{t}"/"heads.npz"
        if digest(file) != manifest["stages"][t]["sha256"]:
            raise ValueError("locked heads changed during evaluation")
        with np.load(file, allow_pickle=False) as archive:
            model = dict(archive)
        path = args.p1c/f"T{t}"/"step_200"/"predictions.npz"
        reference = dict(zip(keys, read_arrays(path, keys)))
        reports, row, pairs = evaluate_stage(model, x, ids, y, tasks[:t+1],
                                              reference, births, folder)
        stages.append(reports)
        cohorts.append(row)
        comparisons.append(pairs)
    if len(stages) != len(tasks):
        raise ValueError("incomplete dev stream")
    summary = summarize(stages)
    summary["training_lock"] = digest(args.locked/"locked.json")
    support_pairs = [r["R10-R00"] for r in comparisons[1:]]
    summary["new_reachable_R10"] = sum(r["new_reachable"] for r in support_pairs)
    summary["new_rescued_outside_bound_R10"] = sum(r["new_rescued_outside_bound"] for r in support_pairs)
    summary["new_net_R10"] = sum(r["new"]["net"] for r in support_pairs)
    if summary["new_net_R10"] != summary["outputs"]["R10"]["new_correct"]-summary["outputs"]["R00"]["new_correct"]:
        raise ArithmeticError("inconsistent new sample pairing")
    for arm in ARMS:
        rows = [r[arm] for r in cohorts]
        save(args.output/f"{arm}_trajectory.json",
             dict(trajectory=metrics.trajectory(rows), classes=metrics.class_matrices(rows)))
    save(args.output/"summary.json", summary)
    return summary
