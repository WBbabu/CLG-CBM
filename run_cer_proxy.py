"""Stage I only. No P6 or holdout data, no proxy-dependent training decisions."""
import argparse
from pathlib import Path

import numpy as np
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

from models.cer_e0 import ConceptPool
from models.cer_joint_train import fit_block, l1_scale_audit
from utils.cer_four_io import digest, save
from utils.cer_metrics import winner
from utils.cer_proxy_archive import archive_birth
from utils import cer_proxy_candidates as candidates
from utils import cer_proxy_gmpa as gmpa
from utils import cer_proxy_io as io
from utils.cer_proxy_panel import panel
from utils.cer_proxy_risk import risk_and_grad
from utils.cer_proxy_stream import split_t0
from utils.cer_resources import PhaseResources
from utils.cer_snapshot import read


SEED = 1993


def prepare(root, plan, checkpoint=None):
    if plan.startswith("synthetic") != (checkpoint is None):
        raise ValueError("only the T0 training-split study requires a local CLIP checkpoint")
    protocol = dict(version=1, plan=plan, tasks=split_t0(plan), seed=SEED,
                    checkpoint=None if checkpoint is None else digest(checkpoint),
                    implementation=io.implementation(), times=candidates.TIMES,
                    epochs=[30, 60], trial=[5, 20], slots=2, probes_per_slot=4)
    with io.publish(root) as out:
        save(out / "l1-scale.json", l1_scale_audit())
        save(out / "protocol.json", dict(protocol, l1_hash=digest(out / "l1-scale.json")))


def inherit(stages, d):
    pool = ConceptPool()
    if not stages:
        return pool, [], None, np.empty((0, d))
    last = stages[-1]
    book = read(last / "book.json")
    pool.records = book["records"]
    pool.ids = {r["text"].casefold(): r["id"] for r in pool.records}
    pool.axes = np.load(last / "text.npy", allow_pickle=False)
    old = io.load_model(last, "final")
    # No previous per-image data, soft groups, risk bounds or optimizer states.
    views = [io.load_view(folder, "P1") for folder in stages]
    means = np.vstack([v["means"] for v in views])
    if (not np.array_equal(np.concatenate([v["labels"] for v in views]), np.arange(len(means)))
            or len(means) != len(old["W"]) or len(old["U"]) != 10 * len(means)
            or pool.axes.shape != (len(pool.ids), d) or len(pool.records) != len(pool.ids)):
        raise ValueError("invalid inherited state")
    return pool, book["names"], old, means


def fit_common(U, W, T, x, y, means, classes, seed, stretch):
    n = len(means)
    def fit(u, w, epochs, fixed):
        points = range(0, epochs+1, 10) if fixed else (0, 5, 15, 25)
        return fit_block(u, w, T, 10*n, x, y, means, epochs, seed+int(fixed),
                         fixed=fixed, checkpoints=points)

    search = fit(U, W, 30, False)
    u, w, _ = search[30]
    fixed = fit(u, w, 60, True)
    long = fit(u, w, 90, True) if stretch else {}
    report = {}
    for mode, path in (("search", search), ("fixed", fixed), ("stretch", long)):
        rows, previous = [], None
        for epoch, (axes, head, metrics) in sorted(path.items()):
            pred = winner((x @ axes.T) @ head.T, classes)
            guard = candidates.current_guard(axes, head, x, y, classes, n)
            flips = int(np.sum(pred != previous)) if previous is not None else None
            rows.append(dict(metrics, correct=guard["correct"], no=guard["no"],
                             within_correct=guard["within"], guard=guard, flips=flips, at=epoch))
            previous = pred
        if rows:
            report[mode] = rows
    losses = [fixed[i][2]["objective"] for i in (40, 50, 60)]
    threshold = .001 * max(1., abs(losses[-1]))
    report["flat_windows"] = bool(np.max(np.abs(np.diff(losses))) < threshold)
    report["residual_reduced"] = bool(fixed[60][2]["prox_residual"] <= .1*fixed[0][2]["prox_residual"])
    if stretch:
        base, extra = report["fixed"][-1], report["stretch"][-1]
        a, b = base["guard"], extra["guard"]
        gain = base["objective"] - extra["objective"]
        report["extended"] = dict(objective_gain=gain, new_correct_gain=b["correct"]-a["correct"],
                                  longer_indicated=candidates.passes(b, a) and
                                  (gain >= threshold or b["correct"]-a["correct"] >= .002*len(x)))
    states = {i: search[i] for i in candidates.TIMES[:-1]}
    states[90] = fixed[60]
    return states, report, long[90] if stretch else None


def save_model(folder, key, U, W, active):
    np.savez(folder / "models" / (key + ".npz"), U=U, W=W, active=active)


def lock_pairs(out, states, pool, active, allowed, x, y, means, classes, t, last):
    n = len(means)
    anchor = candidates.current_guard(*states[5][:2], x, y, classes, n)
    probes, panels = [], {}
    for epoch, (u, w, _) in states.items():
        # Fix the random panel, deletion positions and sample order across time.
        # Gradient proposals can change as the classifier evolves.
        seed = SEED + 1000*t
        save_model(out, f"base{epoch}", u, w, active)
        specs = candidates.propose_common(u, w, active, pool, allowed, n*10, x, y, n, seed)
        for spec in specs:
            if spec["kind"] == "swap":
                records = pool.records[spec["word"]]["sources"]
                spec["sources"] = sorted({int(item["class"]) for item in records})
        panels[str(epoch)] = panel(u, w, active, pool, allowed, x, y, n, t, specs)
        guards = {}
        for spec in specs:
            extend = epoch == 15 and (t == 1 or last) and spec["position"] in (0, None)
            branch = candidates.refit_equal(u, w, active, pool.axes, spec, n*10, x, y, means,
                                            seed+100, extend)
            for budget, U, W, ids, metrics in branch:
                key = f'e{epoch}-h{budget}-{spec["key"]}'
                save_model(out, key, U, W, ids)
                guard = candidates.current_guard(U, W, x, y, classes, n)
                metrics.update(correct=guard["correct"], no=guard["no"], within_correct=guard["within"])
                if spec["kind"] == "keep":
                    guards[budget] = guard
                feasible = candidates.passes(guard, anchor) and candidates.passes(guard, guards[budget])
                probes.append(dict(point=key, epoch=epoch, budget=budget, spec=spec,
                                   guard=guard, feasible=feasible, fit=metrics, seed=seed+100))
    return probes, panels


def trace_stage(out, t, stages, source, plan):
    ids, x, y, terms, text = source.arrive(t)
    classes = list(sum(source.tasks[:t+1], ()))
    pool, names, previous, means = inherit(stages, x.shape[1])
    n = len(means)
    end = len(classes)
    if (not np.array_equal(np.unique(y), np.arange(n, end)) or len(set(ids)) != len(y)
            or set(row[0] for row in terms) != set(range(n, end))):
        raise ValueError("missing or future class")
    names.extend(sorted({name for _, name, _ in terms}))
    candidates.add_words(pool, t, terms, text)
    allowed = candidates.eligible(pool, names)
    U, W, active = candidates.extend(pool, allowed, x, y, means, previous)
    save(out / "book.json", dict(records=pool.records, names=names))
    np.save(out / "text.npy", pool.axes, allow_pickle=False)
    (out / "models").mkdir()
    last = t == len(source.tasks)-1
    stretch = plan in ("synthetic", "synthetic-long", "long1993") and (t == 0 or last)
    snapshots, training, extended = fit_common(U, W, pool.axes[active], x, y, means,
                                              classes, SEED + 100*t, stretch)
    u, w, _ = snapshots[90]
    save_model(out, "final", u, w, active)
    if extended is not None:
        save_model(out, "extended", *extended[:2], active)
    probes, panels = (lock_pairs(out, snapshots, pool, active, allowed, x, y, means, classes, t, last)
                      if n else ([], {}))
    save(out / "trace.json", dict(stage=t, classes=classes, birth_hash=io.fingerprint(ids, x, y),
                                  id_hash=io.fingerprint(ids),
                                  n=len(y), training=training, probes=probes, panels=panels,
                                  inputs=source.provenance(t),
                                  eligible=len(allowed), selected=len(active),
                                  rank={str(e): candidates.rank_audit(s[0]) for e, s in snapshots.items()}))
    # The sole write of richer birth statistics follows the last training decision.
    (out / "views").mkdir()
    views = archive_birth(x, y, io.affine(dict(U=u, W=w)))
    views["P5"] = gmpa.fit_birth(x, y, t, SEED)
    for name, view in views.items():
        np.savez(out / "views" / (name + ".npz"), **view)


def trace(root, source, stop_after=None):
    protocol = io.protocol_at(root)
    if [list(row) for row in source.tasks] != protocol["tasks"]:
        raise ValueError("source order differs from plan")
    if stop_after is not None and not 0 <= stop_after < len(source.tasks):
        raise ValueError("stop-after must name a scheduled task")
    stages, parent = io.states(root, protocol, complete=False)
    for t, folder in enumerate(stages):
        meta = read(folder / "trace.json")
        if (meta["inputs"] != source.provenance(t)
                or meta["id_hash"] != io.fingerprint(source.training_ids(t))):
            raise ValueError("training source changed across restart")
    end = len(source.tasks) if stop_after is None else stop_after + 1
    for t in range(len(stages), end):
        folder = root / f"T{t}"
        with io.publish(folder) as out:
            with PhaseResources("cpu") as timer:
                trace_stage(out, t, stages, source, protocol["plan"])
            save(out / "resources.json", timer.report())
            io.commit_unit(out, parent, folder.name)
        stages.append(folder)
        parent = digest(folder / "manifest.json")
        print(f"T{t} complete, {timer.wall:.2f} s", flush=True)


def score_arm(stages, name):
    """Score all locked actions, one view type at a time, including every rejected action."""
    current = stages[-1]
    points = [row["point"] for row in read(current / "trace.json")["probes"]]
    views = []
    for t, birth in enumerate(stages[:-1]):
        view = io.load_view(birth, name)
        if name == "P5":
            view = gmpa.sample_fixed(view, len(stages)-1, SEED, 400)
        views.append(view)
    results = {}
    for point in points:
        A = io.affine(io.load_model(current, point))
        risks = []
        for view in views:
            if name == "P5":
                x, y = view
                lp = log_softmax(x @ A[:, :-1].T + A[:, -1], axis=1)
                risks.append(dict(value=float(-lp[np.arange(len(y)), y].mean())))
            else:
                value, _, detail = risk_and_grad(A, name, view)
                risks.append(dict(detail, value=float(value)))
        results[point] = risks
    return results


def precommit(probes, counts, scores):
    """Choose from estimates only, before opening P6 or the per-sample evaluator."""
    decisions = {}
    for row in probes:
        if row["spec"]["kind"] != "keep":
            continue
        keep = row["point"]
        group = [r for r in probes if (r["epoch"], r["budget"]) == (row["epoch"], row["budget"])
                 and r["spec"]["kind"] in ("swap", "keep")]
        actions = {}
        for r in group:
            point = r["point"]
            actions[point] = sum(c*v["value"] for c, v in
                                 zip(counts, scores[point], strict=True))/sum(counts)
        tol = 1e-8 * max(1., abs(actions[keep]))
        choices = {}
        for mode in ("raw", "guarded"):
            names = [r["point"] for r in group if mode == "raw" or r["feasible"] or r["point"] == keep]
            best = min(actions[p] for p in names)
            choices[mode] = next(p for p in names if actions[p] <= best+tol)
        decisions[keep] = choices
    return decisions


def score(root):
    protocol = io.protocol_at(root)
    stages, link = io.states(root, protocol)
    for t in range(1, len(stages)):
        folder = root / f"scores-T{t}"
        if folder.exists():
            io.verify_unit(folder, link, folder.name)
            continue
        with io.publish(folder) as out:
            probes = read(stages[t] / "trace.json")["probes"]
            counts = [len(row) for row in protocol["tasks"][:t]]
            decisions = {}
            for name in io.ARMS:
                estimates = score_arm(stages[:t+1], name)
                decisions[name] = precommit(probes, counts, estimates)
                save(out / (name + ".json"), estimates)
            save(out / "decisions.json", decisions)
            io.commit_unit(out, link, folder.name)


def seal(root):
    record = io.lock_record(root, io.protocol_at(root))
    io.publish_lock(root, record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("prepare", "trace", "score", "seal"):
        p = sub.add_parser(cmd)
        p.add_argument("--root", type=Path, required=True)
        if cmd == "prepare":
            p.add_argument("--plan", required=True, choices=io.PLANS)
            p.add_argument("--checkpoint", type=Path)
        if cmd == "trace":
            io.source_args(p)
            p.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    root = args.root
    with threadpool_limits(limits=1), PhaseResources("cpu") as timer:
        if args.command == "prepare":
            prepare(root, args.plan, args.checkpoint)
        elif args.command == "trace":
            trace(root, io.open_source(args, io.protocol_at(root)), args.stop_after)
        elif args.command == "score":
            score(root)
        elif args.command == "seal":
            seal(root)
    print(args.command, timer.report())


if __name__ == "__main__":
    main()
