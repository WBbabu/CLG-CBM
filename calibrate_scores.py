"""Select on validation exports, then evaluate a locked offset on test exports."""
import argparse
import json
from pathlib import Path

import numpy as np


def pairs(directory, source):
    init, step = map(int, directory.name.split("-"))
    if (init, step) not in ((50, 5), (10, 10)):
        raise ValueError("Expected a CIFAR-100 protocol directory")
    signature = None
    for task, total in enumerate(range(init, 101, step)):
        known = total - step if task else 0
        runs = []
        for k in (1, 8):
            path = directory / f"K{k}" / source / f"task-{task:02d}.npz"
            with np.load(path, allow_pickle=False) as archive:
                row = dict(archive)
            meta = (task, total, known, k, source, 1993, init, step)
            keys = ("task", "total", "known", "k", "source", "seed", "init", "increment")
            if tuple(row[key].item() for key in keys) != meta:
                raise ValueError(f"Metadata mismatch in {path}")
            current = (row["order"].tolist(), row["split"].item())
            if signature is None:
                signature = current
            if current != signature:
                raise ValueError(f"Class order or split mismatch in {path}")
            ids = row["ids"]
            labels = row["labels"]
            count = 50 if source == "validation" else 100
            if (len(np.unique(ids)) != total * count or len(ids) != len(labels)
                    or len(ids) != total * count
                    or not np.array_equal(np.bincount(labels), np.full(total, count))):
                raise ValueError(f"Incomplete or duplicate samples in {path}")
            permutation = np.argsort(ids)
            for key in ("ids", "labels", "original", "old_score", "new_score", "old_id", "new_id"):
                row[key] = row[key][permutation]
            if not np.isfinite(row["new_score"]).all() or (known and not np.isfinite(row["old_score"]).all()):
                raise ValueError(f"Invalid scores in {path}")
            runs.append(row)
        if any(not np.array_equal(runs[0][key], runs[1][key]) for key in ("ids", "labels")):
            raise ValueError(f"Unpaired {source} samples at task {task}")
        yield tuple(runs)


def gap(row):
    return row["old_score"].astype(np.float64) - row["new_score"].astype(np.float64)


def predict(row, offset):
    if offset == 0 or not row["known"]:
        return row["original"]
    return np.where(gap(row) < offset, row["new_id"], row["old_id"])


def select(tasks):
    tasks = [(a, b) for a, b in tasks if b["known"]]
    edges = np.unique(np.concatenate([[0.0]] + [gap(b) for _, b in tasks]))
    edges = edges[edges >= 0]
    mid = edges[:-1] + np.diff(edges) / 2
    mid = np.where(mid > edges[:-1], mid, edges[1:])
    offsets = np.r_[0., mid, edges[-1] + max(1., abs(edges[-1]))]
    feasible = np.ones(len(offsets), dtype=bool)
    gains = np.zeros(len(offsets))
    for a, b in tasks:
        labels = b["labels"]
        old = labels < b["known"]
        for is_old, mask in ((True, old), (False, ~old)):
            # Positive offsets switch to the new winner strictly above each gap.
            gaps = gap(b)[mask]
            order = np.argsort(gaps)
            old_ok = (b["old_id"][mask] == labels[mask]).astype(int)
            new_ok = (b["new_id"][mask] == labels[mask]).astype(int)
            changes = np.r_[0, np.cumsum((new_ok - old_ok)[order])]
            correct = old_ok.sum() + changes[np.searchsorted(gaps[order], offsets)]
            correct[0] = np.sum(b["original"][mask] == labels[mask])
            gain = correct - np.sum(a["original"][mask] == labels[mask])
            if is_old:
                feasible &= gain > 0
                gains += gain / mask.sum()
            else:
                feasible &= gain >= 0
    if not feasible.any():
        return None
    best = feasible & (gains == gains[feasible].max())
    interior = np.flatnonzero(best & (offsets > 0))
    return float(offsets[interior[0] if len(interior) else 0])


def report(tasks, offset):
    result = {}
    for name in ("K1", "K8", "K8_calibrated"):
        rows = []
        for a, b in tasks:
            r = a if name == "K1" else b
            pred = predict(r, offset if name == "K8_calibrated" else 0)
            y, known = r["labels"], r["known"]
            old, pred_old, wrong = y < known, pred < known, pred != y
            counts = {src + "_to_" + dst: int((sm & dm & wrong).sum())
                      for src, sm in (("old", old), ("new", ~old))
                      for dst, dm in (("old", pred_old), ("new", ~pred_old))}
            rows.append(dict(task=int(r["task"]), errors=counts,
                        Old=float(100 * (~wrong[old]).mean()) if old.any() else None,
                        New=float(100 * (~wrong[~old]).mean()), total=float(100 * (~wrong).mean())))
        result[name] = dict(tasks=rows, A_avg=float(np.mean([r["total"] for r in rows])),
                            A_last=rows[-1]["total"])
    result["test_target_met"] = all(c["Old"] > a["Old"] and c["New"] >= a["New"]
            for a, c in zip(result["K1"]["tasks"][1:], result["K8_calibrated"]["tasks"][1:]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "evaluate"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    lock = args.directory / "validation-selection.json"
    if args.stage == "select":
        tasks = list(pairs(args.directory, "validation"))
        offset = select(tasks)
        first = tasks[0][0]
        selection = dict(offset=offset, split=first["split"].item(), order=first["order"].tolist(),
                         protocol=args.directory.name, feasible=offset is not None)
        with lock.open("x", encoding="utf8") as out:
            json.dump(selection, out)
        print(selection if offset is not None else "No common feasible validation offset")
    else:
        selection = json.loads(lock.read_text(encoding="utf8"))
        if not selection["feasible"] or selection["protocol"] != args.directory.name:
            raise ValueError("No feasible locked selection for this protocol")
        tasks = list(pairs(args.directory, "test"))
        first = tasks[0][0]
        if (selection["split"], selection["order"]) != (first["split"].item(), first["order"].tolist()):
            raise ValueError("Test split or class order differs from validation")
        print(json.dumps(report(tasks, selection["offset"]), indent=2))


if __name__ == "__main__":
    main()
