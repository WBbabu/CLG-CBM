"""Read-only comparison of two complete, sealed CER-P1 development runs."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from main_cer import BASE, _pairing, _pairing_hash, _stage_identity, _study_config
from utils import cer_metrics, cer_proxy_io as io
from utils.cer_formal_stream import schedule
from utils.cer_four_io import digest
from utils.cer_snapshot import read


METRICS = ("A_avg", "Old", "New", "Last", "A_inc", "Old_within", "New_within",
           "new_correct", "OO", "ON", "NO", "NN")


def _pred(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in ("sample_id", "true_class", "pred_class")}


def _connections(root, reports):
    # Pool only counts. A masked link at one checkpoint is not an independent test subject.
    counts = Counter()
    tasks = []
    for t, report in enumerate(reports[1:], 1):
        link = report["concepts"]["readout"]
        sample = report["sampling"]
        effects = report["concepts"]["added_mask_to_intact"]
        delta = effects["old_rows"]
        if sample["observed_last_closure"] != sample["ended_zero"]:
            raise ValueError("missing final closure measurements")
        row = dict(ever=sample["ever"], cleared=sample["ended_zero"],
                   final=link["old_connections"], added=link["added"], old_used=link["old_added"],
                   new_used=link["new_added"], shared=link["shared_added"],
                   old_rows_old_net=delta["old"]["net"], old_rows_new_net=delta["new"]["net"],
                   all_rows_old_net=effects["all_rows"]["old"]["net"],
                   all_rows_new_net=effects["all_rows"]["new"]["net"])
        if row["ever"] != row["cleared"] + row["final"]:
            raise ValueError("final connection counts disagree")
        counts.update(row)
        tasks.append(dict(task=t, **row))
    cleared = {g: Counter() for g in ("old", "new")}
    with (root/"summary"/"last_closures.csv").open(encoding="utf8", newline="") as f:
        for entry in csv.DictReader(f):
            for group, summary in cleared.items():
                net = int(entry[group+"_rescued"]) - int(entry[group+"_damaged"])
                summary["positive" if net > 0 else "negative" if net < 0 else "tied"] += 1
    if any(sum(row.values()) != counts["cleared"] for row in cleared.values()):
        raise ValueError("unpaired closure observations")
    return dict(totals=dict(counts), single_link_net=cleared, stages=tasks)


def _load(root, name):
    p = read(root/"protocol.json")
    cfg, tasks = p["config"], p["tasks"]
    _study_config(cfg)
    if (cfg.get("study") != name or not p["diagnostics"] or p["model"] != "CER-P1"
            or cfg["split"] != "dev" or len(tasks) < 2):
        raise ValueError(f"expected a completed {name} development run with diagnostics")
    if cfg["dataset"] == "cifar100" and tasks != list(map(list, schedule(cfg))):
        raise ValueError("registered class order mismatch")
    parent = digest(root/"protocol.json")
    stages, evaluations, predictions, reports = [], [], [], []
    for t in range(len(tasks)):
        train, test = (root/part/f"T{t}" for part in ("train", "eval"))
        # Only training.json is consumed. Verify its parent chain without reading
        # the potentially large collection of unused intermediate heads.
        lock = read(train/"manifest.json")
        if (lock["label"] != train.name or lock["parent"] != parent
                or lock["files"]["training.json"] != digest(train/"training.json")):
            raise ValueError(f"invalid training lock at {train.name}")
        parent = digest(train/"manifest.json")
        evaluations.append(io.verify_unit(test, parent, test.name))
        training = read(train/"training.json")
        pred, row = _pred(test/"predictions.npz"), read(test/"metrics.json")
        if (training["task"] != t or len(training["epochs"]) != 30+cfg["fixed_epochs"]
                or row["classes"] != sum(tasks[:t+1], []) or row["n_old"] != len(sum(tasks[:t], []))
                or len(np.unique(pred["sample_id"])) != len(pred["sample_id"])):
            raise ValueError(f"invalid stage at {train.name}")
        stages.append(_stage_identity(training, row, pred))
        reports.append(row)
        predictions.append(pred)
    folder = root/"summary"
    io.verify_unit(folder, evaluations, "summary")
    result = read(folder/"results.json")
    identity = _pairing(p, stages)
    if (result["config"] != cfg or read(folder/"identity.json") != identity
            or result["pairing_hash"] != _pairing_hash(identity)):
        raise ValueError("invalid pairing identity")
    return result, identity, predictions, reports


def _zero_safe_pair(a, b, mask):
    if not mask.any():
        return dict(n=0, rescued=0, damaged=0, net=0, delta_pp=None)
    return cer_metrics.paired(cer_metrics.restrict(a, mask), cer_metrics.restrict(b, mask))


def _birth_no(a, b, old, reference, other):
    """Hold the F0 birth NO set and the original rival fixed for both outcomes."""
    ids, truth = a["sample_id"], a["true_class"]
    mask = np.isin(ids, list(reference))
    if int(mask.sum()) != len(reference):
        raise ValueError("missing follow-up of birth NO")
    rivals = np.asarray([reference[i] for i in ids[mask]])
    def outcomes(p):
        pred = p["pred_class"][mask]
        ok = pred == truth[mask]
        same = pred == rivals
        oo = np.isin(pred, old) & ~ok
        return dict(recovered=int(ok.sum()), OO=int(oo.sum()), OO_same_F0=int(same.sum()),
                    OO_other=int((oo & ~same).sum()), ON=int((~ok & ~oo).sum()))
    return dict(F0=outcomes(a), F1=outcomes(b), paired=_zero_safe_pair(a, b, mask),
                common=len(reference.keys() & other.keys()), only_F0=len(reference.keys()-other.keys()),
                only_F1=len(other.keys()-reference.keys()))


def _paired_stages(left, right, reports):
    born_ok, birth_a, birth_b = set(), {}, {}
    rows = []
    for t, (a, b, report) in enumerate(zip(left, right, reports, strict=True)):
        classes, h = report["classes"], report["n_old"]
        pair = cer_metrics.paired_groups(a, b, classes, h)
        ids, truth = a["sample_id"], a["true_class"]
        old = np.isin(truth, classes[:h])
        if h:
            correct = np.isin(ids, list(born_ok))
            pair["birth_correct"] = _zero_safe_pair(a, b, old & correct)
            pair["birth_error"] = _zero_safe_pair(a, b, old & ~correct)
            if pair["birth_correct"]["net"]+pair["birth_error"]["net"] != pair["old"]["net"]:
                raise ArithmeticError("unbalanced birth partition")
            pair["fixed_NO"] = _birth_no(a, b, classes[:h], birth_a, birth_b)
        rows.append(dict(task=t, **pair))
        # Add the current cohort only after follow-up, so T10 birth NO is censored.
        born_ok.update(ids[~old & (truth == a["pred_class"])])
        for pred, index in ((a, birth_a), (b, birth_b)):
            no = ~old & np.isin(pred["pred_class"], classes[:h])
            index.update(zip(ids[no], pred["pred_class"][no], strict=True))
    return rows


def compare(f0, f1):
    a, ia, left, ra = _load(f0, "F0")
    b, ib, right, rb = _load(f1, "F1")
    if ia != ib:
        fields = [k for k in ia if k != "stages" and ia[k] != ib.get(k)]
        for t, (x, y) in enumerate(zip(ia["stages"], ib["stages"])):
            fields.extend(f"T{t}.{k}" for k in x if x[k] != y.get(k))
        raise ValueError("unpaired inputs: " + ", ".join(fields))
    last = rb[-1]
    late = _pred(f0/"eval"/f"T{len(left)-1}"/"L90.npz")
    inheritance = cer_metrics.paired_groups(late, right[-1], last["classes"], last["n_old"])
    l90 = a["local"]["endpoints"]["L90"]
    inheritance["error_delta"] = {k: v-l90[k] for k, v in last["errors"].items()}
    inheritance["ce_delta"] = {k: last[k]-l90[k] for k in ("old_ce", "new_ce")}
    paired = _paired_stages(left, right, ra)
    if sum(row["new"]["net"] for row in paired[1:]) != b["new_correct"]-a["new_correct"]:
        raise ArithmeticError("paired net and total new correct count disagree")
    return dict(pairing_hash=a["pairing_hash"],
                F0={k: a[k] for k in METRICS}, F1={k: b[k] for k in METRICS},
                delta={k: b[k]-a[k] for k in METRICS}, stages=paired,
                local=a["local"], F1_minus_L90=inheritance,
                own_NO={s: r["competition"]["no_final"] for s, r in (("F0", a), ("F1", b))},
                links=dict(F0=_connections(f0, ra), F1=_connections(f1, rb)))


def _unique(name):
    path = BASE/"results"/"CER-CBM"/"formal"/name
    matches = [p for p in path.glob(name+"-*") if (p/"summary"/"manifest.json").is_file()]
    if len(matches) != 1:
        raise ValueError(f"found {len(matches)} completed {name} runs, supply --{name.lower()} explicitly")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f0", type=Path)
    parser.add_argument("--f1", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    f0, f1 = args.f0 or _unique("F0"), args.f1 or _unique("F1")
    result = compare(f0, f1)
    if args.json:
        print(json.dumps(result, allow_nan=False))
        return
    print("PAIRED", f0.name, f1.name, result["pairing_hash"])
    print(*METRICS)
    for name in ("F0", "F1", "delta"):
        print(name, *(round(result[name][k], 6) for k in METRICS))
    print("F1-F0 task | all old new (rescue damage net) | F0 birth-error birth-correct net")
    for row in result["stages"]:
        print(row["task"], *((row[k]["rescued"], row[k]["damaged"], row[k]["net"])
                             for k in ("all", "old", "new") if k in row),
              *(row[k]["net"] for k in ("birth_error", "birth_correct") if k in row))
    for name, entry in sorted(result["local"]["endpoints"].items()):
        print(name, {k: round(v, 6) for k, v in entry.items()})
    print("Interaction", result["local"]["interaction"])
    print("F1-L90", result["F1_minus_L90"])
    print("Fixed F0 birth NO", result["stages"][-1]["fixed_NO"])
    for name in ("F0", "F1"):
        print(name, "own NO", result["own_NO"][name])
        print(name, "links", result["links"][name]["totals"],
              "last closures", json.dumps(result["links"][name]["single_link_net"]))


if __name__ == "__main__":
    main()
