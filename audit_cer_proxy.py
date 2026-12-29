"""Offline P6 and holdout evaluator. All task heads and estimates must first be sealed."""
import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

from utils import cer_metrics as metrics
from utils import cer_proxy_io as io
from utils import cer_proxy_device as dev
from utils.cer_proxy_effect import effect
from utils.cer_four_io import digest, save
from utils.cer_snapshot import read


def _ce(logits, y):
    return float(-log_softmax(logits, axis=1)[np.arange(len(y)), y].mean())


def _evaluate(model, batch, classes, n_old):
    ids, x, y = batch
    response = x @ model["U"].T
    logits = response @ model["W"].T
    pred, info = metrics.predictions(ids, classes[y], classes, logits, n_old)
    pred["ce"] = -log_softmax(logits, axis=1)[np.arange(len(y)), y]
    old = y < n_old
    info["old_ce"] = _ce(logits[old], y[old]) if n_old else None
    info["new_ce"] = _ce(logits[~old], y[~old])
    return pred, info


def paired(before, after, classes, n_old, birth):
    parts = metrics.paired_groups(before, after, classes, n_old)
    old = np.isin(before["true_class"], classes[:n_old])
    if birth.shape != old.shape or birth.dtype != bool:
        raise ValueError("missing fixed birth cohort")
    for name, subset in [("birth_error", old & ~birth), ("birth_correct", old & birth)]:
        parts[name] = (metrics.paired(metrics.restrict(before, subset), metrics.restrict(after, subset))
                       if subset.any() else dict(rescued=0, damaged=0, net=0, n=0, delta_pp=None))
    if parts["old"]["net"] != parts["birth_error"]["net"] + parts["birth_correct"]["net"]:
        raise ArithmeticError("birth partition mismatch")
    a, b = before["error_type"], after["error_type"]
    parts["direct"] = {k: int(((a == k) & (b == "ok")).sum()-((a == "ok") & (b == k)).sum())
                       for k in ("OO", "ON", "NO", "NN")}
    both_wrong = (a != "ok") & (b != "ok")
    changed = both_wrong & (before["pred_class"] != after["pred_class"])
    parts["wrong_to_wrong"] = int(changed.sum())
    parts["wrong_type_change"] = int((both_wrong & (a != b)).sum())
    parts["wrong_same_type_change"] = int((changed & (a == b)).sum())
    if parts["wrong_to_wrong"] != parts["wrong_type_change"] + parts["wrong_same_type_change"]:
        raise ValueError("inconsistent error labels for matched predictions")
    return parts


def cohort_effects(before, after, birth, sizes):
    """Disjoint old birth batches, in the same order as the P6 risk estimates."""
    result = []
    start = 0
    for size in sizes:
        sl = slice(start, start+size)
        a, b = metrics.restrict(before, sl), metrics.restrict(after, sl)
        pair = metrics.paired(a, b)
        change = ((b["pred_class"] == b["true_class"]).astype(int)
                  - (a["pred_class"] == a["true_class"]).astype(int))
        correct = birth[sl]
        result.append(dict(n=pair["n"], holdout_ce_gain=float((a["ce"]-b["ce"]).mean()),
                           old_net=pair["net"], birth_repair=int(change[~correct].sum()),
                           birth_retention=int(change[correct].sum())))
        start += size
    return result


def _mask_column(model, slot, x, classes, n, pred):
    z = x @ model["U"].T
    w = model["W"][:, slot]
    contribution = z[:, slot, None]*w
    logits = z @ model["W"].T
    report = {}
    for mode in ("old_rows", "new_rows", "all_rows"):
        drop = contribution.copy()
        if mode == "old_rows":
            drop[:, n:] = 0
        elif mode == "new_rows":
            drop[:, :n] = 0
        masked = dict(pred, pred_class=metrics.winner(logits-drop, classes))
        report[mode] = metrics.paired_groups(masked, pred, classes, n)
    return report


def holdout_stage(folder, out, batches, previous_birth):
    meta = read(folder / "trace.json")
    classes = np.asarray(meta["classes"])
    batch = tuple(np.concatenate(a) for a in zip(*batches))
    ids, x, y = batch
    n = int(batches[-1][2].min())
    final, info = _evaluate(io.load_model(folder, "final"), batch, classes, n)
    np.savez_compressed(out / "final.npz", **final)
    current = final["pred_class"] == classes[y]
    birth = np.concatenate([previous_birth, current[y >= n]])
    if n:
        if not np.array_equal(np.flatnonzero(y < n), np.arange(len(previous_birth))):
            raise ValueError("unaligned historical cohort")
        info["birth"] = dict(n=int((y < n).sum()), recovered=int((~birth & current & (y < n)).sum()),
                             damaged=int((birth & ~current & (y < n)).sum()))
    result = dict(final=info, probes={}, input_hash=io.fingerprint(ids, x, y))
    if (folder / "models" / "extended.npz").is_file():
        other, stat = _evaluate(io.load_model(folder, "extended"), batch, classes, n)
        result["extended"] = dict(metrics=stat, pair=metrics.paired_groups(final, other, classes, n))
        np.savez_compressed(out / "extended.npz", **other)
    bases = {}
    old_sizes = [len(part[0]) for part in batches[:-1]]
    for row in meta["probes"]:
        point, spec = row["point"], row["spec"]
        model = io.load_model(folder, point)
        pred, stat = _evaluate(model, batch, classes, n)
        np.savez_compressed(out / (point + ".npz"), **pred)
        pair_key = (row["epoch"], row["budget"])
        if spec["kind"] == "keep":
            bases[pair_key] = pred, model
        before, keep = bases[pair_key]
        stat["pair"] = paired(before, pred, classes, n, birth)
        local = cohort_effects(before, pred, birth, old_sizes)
        for field, stratum in (("old_net","old"), ("birth_repair","birth_error"),
                               ("birth_retention","birth_correct")):
            if sum(r[field] for r in local) != stat["pair"][stratum]["net"]:
                raise ArithmeticError("cohort net counts do not add up")
        stat["cohorts"] = local
        if spec["kind"] in ("swap", "reset"):
            stat["mask"] = _mask_column(model, spec["slot"], x, classes, n, pred)
        if spec["kind"] != "keep":
            stat["effect"] = effect(keep, model, spec["slot"], x, y, classes, n)
        result["probes"][point] = stat
    np.save(out / "birth.npy", birth, allow_pickle=False)
    return result, birth


def check_source(source, protocol):
    if [list(task) for task in source.tasks] != protocol["tasks"]:
        raise ValueError("source class order mismatch")


def audit_batches(root, source, holdout, device=None):
    parts = []
    used = set()
    train = set()
    if holdout:
        for t in range(len(source.tasks)):
            ids = source.training_ids(t)
            meta = read(root / f"T{t}" / "trace.json")
            if io.fingerprint(ids) != meta["id_hash"] or train.intersection(ids):
                raise ValueError("changed or repeated training cohort")
            train.update(ids)
    for t, task in enumerate(source.tasks):
        ids, x, y = source.audit(t, holdout)
        if device and any(not torch.is_tensor(a) or str(a.device) != device for a in (x, y)):
            raise ValueError("audit data are not on the locked device")
        meta = read(root / f"T{t}" / "trace.json")
        if source.provenance(t) != meta["inputs"]:
            raise ValueError("audit source differs from the locked training environment")
        k = len(meta["classes"])
        if (not np.array_equal(np.unique(dev.host(y)), np.arange(k - len(task), k))
                or len(np.unique(ids)) != len(ids) or used.intersection(ids)):
            raise ValueError("unpaired or repeated audit rows")
        if holdout:
            # The original IDs are checked in the audit process, never published to the learner.
            if train.intersection(ids):
                raise ValueError("train/holdout overlap")
        elif dev.fingerprint(ids, x, y) != meta["birth_hash"]:
            raise ValueError("P6 inputs differ from the training cohort")
        used.update(ids)
        parts.append((ids, x, y))
    return parts


def guard_output(root, report):
    a, b = root.resolve(), report.resolve()
    from utils.cer_proxy_stream import REAL_PLANS
    roots = [a.parent/name for name in REAL_PLANS] if a.name in REAL_PLANS else [a]
    if any(path == b or b in path.parents or path in b.parents for path in roots):
        raise ValueError("audit output and learner directory must be separate")
    report.mkdir(exist_ok=True)


def training_effects(folder, batches, result):
    """Only after sealing. No historical or current examples leave the auditor."""
    meta = read(folder / "trace.json")
    _, x, y = tuple(np.concatenate(col) for col in zip(*batches))
    n = int(batches[-1][2].min())
    classes = np.asarray(meta["classes"])
    bases = {}
    for row in meta["probes"]:
        spec = row["spec"]
        key = row["epoch"], row["budget"]
        if spec["kind"] == "keep":
            bases[key] = io.load_model(folder, row["point"])
            continue
        model = io.load_model(folder, row["point"])
        result[row["point"]]["effect"] = effect(bases[key], model, spec["slot"], x, y, classes, n)


def audit(root, report, kind, source):
    from utils.cer_proxy_truth import truth_stage

    if kind not in ("truth", "holdout"):
        raise ValueError("invalid audit role")
    p = io.verify_lock(root)
    io.audit_barrier(root, p)
    check_source(source, p)
    guard_output(root, report)
    seal = digest(root / "locked.json")
    runtime = p.get("runtime")
    device = runtime["device"] if runtime else None
    if runtime:
        from utils import cer_proxy_torch_eval as ev, cer_proxy_torch_truth as truth
    batches = audit_batches(root, source, kind == "holdout", device)
    birth = torch.empty(0, dtype=torch.bool, device=device) if runtime else np.empty(0, bool)
    for t in range(len(batches)):
        if not t and kind == "truth":
            continue
        folder = report / f"{kind}-T{t}"
        if folder.exists():
            io.verify_unit(folder, seal, folder.name)
            if kind == "holdout":
                prefix = (ev.join(batches[:t+1]) if runtime else
                          tuple(np.concatenate(col) for col in zip(*batches[:t+1])))
                if dev.fingerprint(*prefix) != read(folder / "result.json")["input_hash"]:
                    raise ValueError("cannot restore a different holdout prefix")
                birth = np.load(folder / "birth.npy", allow_pickle=False)
                if runtime:
                    birth = dev.tensor(birth, device, torch.bool)
            continue
        with io.publish(folder) as out:
            with dev.Meter(device or "cpu") as timer:
                if runtime and kind == "truth":
                    with dev.region("truth"):
                        result = truth.truth_stage(root, t, batches[:t], device, runtime["chunk"])
                    with dev.region("train_effects"):
                        ev.training_effects(root / f"T{t}", batches[:t+1], result)
                elif runtime:
                    with dev.region("holdout"):
                        result, birth = ev.holdout_stage(root / f"T{t}", out, batches[:t+1], birth)
                elif kind == "truth":
                    result = truth_stage(root, t, batches[:t])
                    training_effects(root / f"T{t}", batches[:t+1], result)
                else:
                    result, birth = holdout_stage(root / f"T{t}", out, batches[:t+1], birth)
            save(out / "result.json", result)
            save(out / "resources.json", timer.report())
            io.commit_unit(out, seal, folder.name)
        print(f"{kind} T{t} complete, {timer.wall:.2f} s", flush=True)


def summarize(root, report):
    from utils.cer_proxy_analysis import stage_summary, trajectory

    p = io.verify_lock(root)
    io.audit_barrier(root, p)
    guard_output(root, report)
    seal = digest(root / "locked.json")
    results, stages = [], []
    for t in range(len(p["tasks"])):
        hold = report / f"holdout-T{t}"
        io.verify_unit(hold, seal, hold.name)
        held = read(hold / "result.json")
        results.append(held)
        if t:
            truth = report / f"truth-T{t}"
            io.verify_unit(truth, seal, truth.name)
            trace = read(root / f"T{t}" / "trace.json")
            decisions = read(root / f"scores-T{t}" / "decisions.json")
            stages.append(stage_summary(trace, read(truth / "result.json"), held["probes"], decisions))
    summary = trajectory(p, results, stages)
    summary["protocol"] = dev.common_protocol(p)
    if "runtime" in p:
        summary.update(runtime=p["runtime"], run_name=p["run_name"], seal=seal)
    with io.publish(report / "summary") as out:
        save(out / "summary.json", summary)
        io.commit_unit(out, seal, "summary")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("verify", "truth", "holdout", "summarize"):
        p = sub.add_parser(cmd)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--device", choices=("cuda:0", "cpu"))
        if cmd != "verify":
            p.add_argument("--report", type=Path, required=True)
        if cmd in ("truth", "holdout"):
            io.source_args(p)
    group = sub.add_parser("compare")
    group.add_argument("--summaries", type=Path, nargs=4, required=True)
    group.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cpu"
    if args.command != "compare":
        protocol = io.execution(args.root, args.device)
        device = protocol["runtime"]["device"]
        print("run", protocol["run_name"], "device", device, "root", args.root, flush=True)
    with threadpool_limits(limits=1), dev.Meter(device) as timer:
        if args.command == "compare":
            from utils.cer_proxy_analysis import compare
            summaries = []
            for path in args.summaries:
                if path.name != "summary.json":
                    parser.error("expected a locked summary.json")
                parent = read(path.parent / "manifest.json")["parent"]
                io.verify_unit(path.parent, parent, "summary")
                item = read(path)
                if item["seal"] != parent or item["runtime"]["device"] != "cuda:0":
                    raise ValueError("comparison requires sealed CUDA reports")
                summaries.append(item)
            save(args.output, compare(summaries))
        elif args.command == "summarize":
            summary = summarize(args.root, args.report)
            print(summary["carrier"], summary["overall"]["P4"])
        else:
            protocol = io.verify_lock(args.root)
            if args.command != "verify":
                io.audit_barrier(args.root, protocol)
                audit(args.root, args.report, args.command, io.open_source(args, protocol))
    print(args.command, timer.report())


if __name__ == "__main__":
    main()
