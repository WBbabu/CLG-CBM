"""Independent A/B/C four-step trajectories on deterministic synthetic snapshots."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cer_synthetic import fixture
from test_cer_four import reference_config, synthetic_snapshots
from utils.cer_competition import (GROUPS, build_graph, exchange_support, no_row_effects,
                                   semantic_audit, slopes)
from utils.cer_joint import STRATEGIES, noise_budget, overall, solve_joint
from utils.cer_resources import PhaseResources
from utils.cer_snapshot import load_train_snapshot, refit


def cases(case, seed):
    if case == "large":
        yield fixture(seed, 95, 5, 512, 7092, 400)
    elif case == "small":
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tasks = reference_config()["tasks"]
            snap = None
            for t, _ in enumerate(synthetic_snapshots(root, tasks, 512, 400, 2, seed=seed)):
                snap = load_train_snapshot(root, t, tasks[t], snap)
                if t:
                    yield snap, {c: f"class{c}" for c in snap.stats.classes}
    else:
        yield fixture(seed, 20, 5, 80, 180, 80)


def rotation(snap, left, right):
    i, j = np.triu_indices(len(left.classes), 1)
    def normal(head):
        a = slopes(head, snap.axes)
        d = a[i]-a[j]
        return d/np.linalg.norm(d, axis=1)[:, None]
    cos = (normal(left)*normal(right)).sum(axis=1)
    return np.percentile(np.degrees(np.arccos(np.clip(cos, -1, 1))), [50, 95])


def compare(snap, names, key, tables):
    graph = build_graph(snap)
    budget = noise_budget(snap, graph)
    support, ledger = exchange_support(snap, graph, semantic_audit(snap, names), cap=4)
    rebuilt = refit(snap.stats, snap.axes, support, snap.penalties)
    no = no_row_effects(snap, graph, rebuilt, ledger)
    tables["rows"].extend({**key, **row} for row in no)
    for strategy in STRATEGIES:
        heads = dict(R00=snap.base, R10=rebuilt)
        for source, arm in (("R00", "R01"), ("R10", "R11")):
            info = dict(**key, strategy=strategy, arm=arm)
            anchor = heads[source]
            with PhaseResources("cpu") as timer:
                head, first, log = solve_joint(snap, anchor, graph, budget, 4, strategy)
            heads[arm] = head
            assert log["local_safe"] and log["used"] <= budget*(1+1e-8)
            assert log["accepted"] == log["ordinary_steps"]+log["strict_steps"]
            steps = []
            cost = 0
            for turn in log["iterations"]:
                selected = turn["selected_attempt"]
                for i, attempt in enumerate(turn["attempts"]):
                    cost += len(attempt["rejected"])
                    row = dict(**info, iteration=turn["iteration"], strict=attempt["strict"],
                               selected=selected == i, eta=attempt["eta"], feasible=attempt["feasible"],
                               rejected=len(attempt["rejected"]), trigger=turn["strict_trigger"],
                               reason=attempt.get("stop"))
                    value = attempt.get("candidate")
                    for k, name in enumerate(GROUPS):
                        row[name] = value["actual"][k] if value else None
                    row["gain"] = value["min_gain"] if value else None
                    row["needs_tol"] = bool(value["protection_needs_tol"]) if value else None
                    tables["attempts"].append(row)
                if selected is None:
                    continue
                a = turn["accepted"]
                steps.append(dict(**info, iteration=turn["iteration"],
                                  selected=turn["selected_direction"], recovery=turn["recovery"],
                                  **dict(zip(GROUPS, a["actual"])), min_gain=a["min_gain"],
                                  backtracks=a["backtracks"], used_fraction=a["used_fraction"],
                                  needs_tol=bool(a["protection_needs_tol"]),
                                  weight_step=np.linalg.norm(a["weight_change"]),
                                  bias_step=np.linalg.norm(a["bias_delta"])))
            tables["steps"].extend(steps)
            p50, p95 = rotation(snap, anchor, head)
            tables["heads"].append(dict(
                **info, **dict(zip(GROUPS, log["final"]-log["initial"])),
                accepted=log["accepted"], stop=log["stop"], ordinary=log["ordinary_steps"],
                strict=log["strict_steps"], recovery=log["recovery_steps"],
                selected_backtracks=sum(v["backtracks"] for v in steps), all_rejected=cost,
                used_fraction=log["used"]/budget, needs_tol=sum(v["needs_tol"] for v in steps),
                weight_change=np.linalg.norm(head.weight-anchor.weight),
                bias_change=np.linalg.norm(head.bias-anchor.bias), angle50=p50, angle95=p95,
                seconds=timer.wall, sampled_MiB=timer.sampled/2**20))
            del log, first
        checks, _ = overall(snap, graph, heads)
        np.testing.assert_allclose(np.mean([r["delta"] for r in no]),
                                   checks["R10-R00"]["delta"][1], atol=1e-12)
        for pair, data in checks.items():
            tables["protection"].append(dict(
                **key, strategy=strategy, pair=pair, passed=data["passed"],
                **dict(zip(GROUPS, data["delta"])), failures="+".join(data["failed_groups"]),
                violations=data["violations"], maximum=data["largest_violation"]))
        print(key, strategy, "R11 global", checks["R11-R00"]["passed"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("small", "large", "replicate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    tables = {k: [] for k in ("heads", "steps", "attempts", "protection", "rows")}
    with PhaseResources("cpu") as timer:
        for seed in args.seeds:
            for snap, names in cases(args.case, seed):
                compare(snap, names, dict(case=args.case, seed=seed, t=snap.t), tables)
    print(timer.report())
    for name, rows in tables.items():
        with (args.output/(name+".csv")).open("x", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
