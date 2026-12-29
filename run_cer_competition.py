"""CER frozen P1C readouts. Fitting and dev evaluation are separate invocations."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from utils.cer_competition import (GROUPS, DegenerateMargin, build_graph, exchange_support,
                                   no_row_effects, semantic_audit)
from utils.cer_four_io import ARMS, digest, prepare_output, save
from utils.cer_joint import (DEFAULT_STRATEGY, STRATEGIES, SolverError, noise_budget, overall,
                             solve_joint)
from utils.cer_resources import PhaseResources
from utils.cer_snapshot import read, refit, snapshots


def transition(folder, snap, previous):
    """Post-fit drift only. No prior intervention is passed to fit_stage."""
    current, history = {}, {}
    with np.load(folder/"heads.npz", allow_pickle=False) as data:
        for key in ARMS:
            axes = snap.axes[data[key+"_ids"]]
            a = np.einsum("ij,ijd->id", data[key+"_w"], axes)
            current[key] = np.column_stack((a, data[key+"_b"]))
            if previous is not None:
                delta = current[key][:snap.n_old]-previous[key]
                by_row = np.sum((delta @ snap.old.augmented)*delta, axis=1)
                history[key] = dict(drift=by_row.sum(), by_row=by_row)
    if history:
        save(folder/"transition.json", history)
    return current


def semantic_summary(audit):
    def quantiles(values):
        valid = values[np.isfinite(values)]
        return dict(undefined=len(values)-len(valid),
                    percentiles=np.percentile(valid, [0, 10, 50, 90, 100]) if len(valid) else None)
    learned = audit["learned_at"] >= 0
    return {key: dict(size=mask.sum(), changed=audit["changed"][mask].sum(),
                      flagged=np.count_nonzero(audit["flags"][mask]),
                      **{name: quantiles(audit[name][mask]) for name in
                         ("angle_cosine", "response_cosine", "centered_cosine")})
            for key, mask in (("learned", learned), ("unlearned", ~learned))}


def fit_stage(snap, names, folder, max_swaps=4, max_updates=4, block=512,
              strategy=DEFAULT_STRATEGY):
    folder.mkdir()
    audit = semantic_audit(snap, names)
    np.savez_compressed(folder/"semantic.npz", **audit)
    save(folder/"words.json", snap.words)
    save(folder/"semantic_groups.json", semantic_summary(audit))
    heads = {"R00": snap.base}
    first, logs = {}, {}
    record = dict(stage=snap.t, groups=GROUPS, strategy=strategy, dev_pass=None)
    gains = np.zeros(len(snap.stats.classes))
    if not snap.t:
        heads = dict.fromkeys(ARMS, snap.base)
        record.update(shared_t0=True, local_pass=None, global_pass=None)
    else:
        graph = build_graph(snap)
        budget = noise_budget(snap, graph)
        start = perf_counter()
        support, ledger = exchange_support(snap, graph, audit, max_swaps, block)
        record.update(swap_seconds=perf_counter()-start, rates=ledger["rates"], budget=budget)
        ledger["support_sha256"] = sha256(np.asarray(support, dtype="<i8").tobytes()).hexdigest()
        save(folder/"exchanges.json", ledger)
        gains[:] = [sum(entry["delta_j"] for entry in row["path"]) for row in ledger["rows"]]
        heads["R10"] = (snap.base if support == snap.base.support else
                        refit(snap.stats, snap.axes, support, snap.penalties))
        for anchor, arm in (("R00", "R01"), ("R10", "R11")):
            start = perf_counter()
            if arm == "R11" and heads["R10"] is snap.base:
                heads[arm], first[arm], logs[arm] = heads["R01"], first["R01"], logs["R01"]
            else:
                heads[arm], first[arm], logs[arm] = solve_joint(
                    snap, heads[anchor], graph, budget, max_updates, strategy)
            record[arm] = dict(seconds=perf_counter()-start, stop=logs[arm]["stop"],
                               accepted=logs[arm]["accepted"], safe=logs[arm]["local_safe"],
                               strict_steps=logs[arm]["strict_steps"],
                               ordinary_steps=logs[arm]["ordinary_steps"],
                               recovery_steps=logs[arm]["recovery_steps"])
            save(folder/f"{arm}.json", logs[arm])
        comparisons, edges = overall(snap, graph, heads)
        # Hybrid rows are diagnostic only. An undefined hybrid cannot veto a valid arm.
        try:
            rows = no_row_effects(snap, graph, heads["R10"], ledger)
        except DegenerateMargin as error:
            save(folder/"no_rows.json", dict(available=False, reason=str(error)))
        else:
            np.testing.assert_allclose(np.mean([row["delta"] for row in rows]),
                                       comparisons["R10-R00"]["delta"][1], atol=1e-10, rtol=1e-8)
            save(folder/"no_rows.json", dict(available=True, rows=rows))
        record.update(comparisons=comparisons,
                      local_pass={k: v["local_pass"] for k, v in logs.items()},
                      global_pass={k: comparisons[k+"-R00"]["passed"] for k in ARMS[1:]})
        np.savez_compressed(folder/"edges.npz", classes=snap.stats.classes, masks=graph.masks,
                            counts=snap.stats.counts, **edges)
    # Store compact support-local weights; the effective axes are fixed for every arm.
    arrays = dict(classes=snap.stats.classes, birth=snap.births, axes=snap.axes,
                  mean=snap.stats.mean, born=audit["born"], penalties=snap.penalties,
                  learned_at=snap.learned_at, gain=gains)
    for arm, head in heads.items():
        ids = np.array(head.support)
        w = np.take_along_axis(head.weight, ids, axis=1)
        arrays.update({arm+"_ids": ids, arm+"_w": w, arm+"_b": head.bias})
        later = audit["born"][ids] > snap.births[:, None]
        e = snap.axes[ids]
        arrays[arm+"_train_signed"] = w * np.einsum("csd,cd->cs", e, snap.stats.means)
        arrays[arm+"_train_rms"] = np.abs(w)*np.sqrt(np.maximum(
            0., np.einsum("csd,csd->cs", e @ snap.stats.second, e)))
        record[arm+"_later"] = dict(slots=later.sum(), effective=(later & (abs(w) > 1e-12)).sum())
        if arm in first and first[arm] is not None:
            arrays[arm+"_first_w"] = np.take_along_axis(first[arm].weight, ids, axis=1)
            arrays[arm+"_first_b"] = first[arm].bias
    np.savez_compressed(folder/"heads.npz", **arrays)
    save(folder/"training.json", record)
    return record


def fit_snapshot(root, output, max_swaps=4, max_updates=4, block=512,
                 strategy=DEFAULT_STRATEGY):
    if strategy not in STRATEGIES or not 0 <= max_swaps <= 32 or max_updates < 0 or block < 1:
        raise ValueError("invalid independent limits")
    prepare_output(output, root)
    names = read(Path(__file__).parent/"data/cifar100/cifar_label2class.json")
    manifest = dict(max_swaps=max_swaps, max_updates=max_updates, block=block, strategy=strategy,
                    protocol="P1C-200/200 B50-I5 dev s1993", stages=[], dev_pass=None)
    previous = None
    try:
        for snap in snapshots(root):
            folder = output/f"T{snap.t}"
            with PhaseResources("cpu") as resources:
                result = fit_stage(snap, {c: names[str(c)] for c in snap.stats.classes},
                                   folder, max_swaps, max_updates, block, strategy)
                previous = transition(folder, snap, previous)
            save(folder/"resources.json", resources.report())
            manifest["stages"].append(dict(t=snap.t, classes=snap.stats.classes,
                                           sha256=digest(folder/"heads.npz"),
                                           local_pass=result["local_pass"],
                                           global_pass=result["global_pass"]))
            print(f"T{snap.t} fitted in {resources.wall:.2f}s", flush=True)
    except (SolverError, DegenerateMargin, ValueError, ArithmeticError, AssertionError,
            KeyError, np.linalg.LinAlgError, OSError) as error:
        status = ("solver_error" if isinstance(error, (SolverError, np.linalg.LinAlgError))
                  else "numerical_degeneracy" if isinstance(error, DegenerateMargin)
                  else "invalid_input_or_verification")
        save(output/"failure.json", dict(status=status, completed=len(manifest["stages"]),
                                         error=str(error)))
        raise
    if [entry["t"] for entry in manifest["stages"]] != list(range(11)):
        raise ValueError("missing phase")
    for arm in ("R01", "R11"):
        logs = [read(output/f"T{t}"/f"{arm}.json") for t in range(1, 11)]
        stops = [entry["stop"] for entry in logs]
        manifest[arm] = dict(stops={s: stops.count(s) for s in sorted(set(stops))},
                             zero_updates=sum(row["accepted"] == 0 for row in logs),
                             ordinary_steps=sum(row["ordinary_steps"] for row in logs),
                             strict_steps=sum(row["strict_steps"] for row in logs),
                             recovery_steps=sum(row["recovery_steps"] for row in logs),
                             local_pass=sum(row["local_pass"] for row in logs))
    manifest["locked"] = True
    save(output/"locked.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    fit = modes.add_parser("fit")
    fit.add_argument("--max-swaps", type=int, default=4)
    fit.add_argument("--max-updates", type=int, default=4)
    fit.add_argument("--block", type=int, default=512)
    fit.add_argument("--direction-strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY)
    dev = modes.add_parser("evaluate")
    dev.add_argument("--locked", type=Path, required=True)
    dev.add_argument("--checkpoint", type=Path, required=True)
    dev.add_argument("--data-root", type=Path, required=True)
    dev.add_argument("--device", default="cpu")
    for p in (fit, dev):
        p.add_argument("--p1c", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "fit":
        fit_snapshot(args.p1c, args.output, args.max_swaps, args.max_updates, args.block,
                     args.direction_strategy)
    else:
        from utils.cer_four_eval import evaluate_locked_heads
        evaluate_locked_heads(args)


if __name__ == "__main__":
    main()
