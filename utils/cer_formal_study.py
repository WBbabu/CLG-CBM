"""Development-only forensics. None of these files belongs to the inherited state."""
import numpy as np
import torch

from utils import cer_formal_eval, cer_formal_interventions
from utils import cer_proxy_device as dev
from utils import cer_proxy_io as io
from utils.cer_four_io import save
from utils.cer_snapshot import read


PROBE_FIELDS = ("task", "kind", "step", "epoch", "group", "connections", "population",
                "rescued", "damaged", "net", "ce_gain", "margin_gain", "old_rival_margin_gain")
LAST_FIELDS = ("task", "step", "epoch", "class_id", "concept_id", "weight", "final_weight",
               "own_mean", "old_rescued", "old_damaged", "new_rescued", "new_damaged",
               "old_ce_gain", "new_ce_gain")


def probe_rows(root, count):
    groups, final = [], []
    for t in range(1, count):
        data = read(root/"eval"/f"T{t}"/"interventions.json")
        for snap in sorted(data["snapshots"].values(), key=lambda item: (item["step"] is None, item["step"])):
            for i in snap["final_closure_indices"]:
                entry = dict(zip(snap["links"]["fields"], snap["links"]["rows"][i], strict=True))
                final.append(dict(task=t, step=snap["step"], epoch=snap["epoch"], **entry))
            for group in ("all", "cleared", "retained"):
                result = snap[group]
                for pop in ("old", "new"):
                    row = dict(task=t, kind=snap["kind"], step=snap["step"], epoch=snap["epoch"],
                               group=group, connections=result["connections"], population=pop)
                    row.update({k: v for k, v in result[pop].items() if k != "n"})
                    groups.append(row)
    return groups, final


def later_rows(root, tasks):
    """Follow a fixed block of old rows and newly added columns at each later task lock."""
    rows, previous, history = [], np.empty(0, dtype=np.int64), {}
    ends = np.cumsum(list(map(len, tasks)))
    for t, k in enumerate(ends):
        with np.load(root/"train"/f"T{t}"/"models"/"final.npz", allow_pickle=False) as f:
            active, w = f["active"], f["W"]
        if (w.shape != (k, 10*k) or len(active) != 10*k
                or not np.array_equal(previous, active[:len(previous)])):
            raise ValueError("active concept prefix changed")
        previous = active
        for b in range(1, t+1):
            h = ends[b-1]
            live = w[:h, 10*h:10*ends[b]] != 0
            row = dict(added=b, task=t, connections=int(live.sum()), used=int(live.any(0).sum()),
                       gained=None, lost=None)
            if t > b:
                row.update(gained=int((live & ~history[b]).sum()), lost=int((~live & history[b]).sum()))
            history[b] = live
            rows.append(row)
    return rows


def _lifetime(folder, data, classes, active, n):
    if data:
        np.savez_compressed(folder, **data, classes=np.asarray(classes), active=active[10*n:])


def store(folder, state, n, audit, local):
    active = state["model"]["active"]
    classes = state["classes"]
    if audit is not None:
        _lifetime(folder/"lifetime.npz", audit["life"], classes, active, n)
        manifest, models = {}, {}
        for name, item in audit["probes"].items():
            # A window maximum and a closing mask can refer to the same pre-update state.
            checkpoint = models.setdefault(item["step"], name)
            if checkpoint == name:
                np.savez(folder/"models"/(name+".npz"), U=dev.host(item["U"]),
                         W=dev.host(item["W"]), active=active)
            if item["closing"] is not None:
                np.save(folder/(name+".npy"), dev.host(item["closing"]), allow_pickle=False)
            manifest[name] = {k: item[k] for k in ("step", "epoch", "kind", "count")}
            manifest[name]["checkpoint"] = checkpoint
        save(folder/"optimization.json", dict(
            probes=manifest, initial=audit["initial"], rank_initial=audit["rank_initial"],
            rank_final=audit["rank_final"]))
    if local is not None:
        # E60 has exactly one source of truth, the canonical model and training log.
        if set(local) != {"E90", "L60", "L90"}:
            raise ValueError("incomplete local schedule")
        meta = {}
        for name, row in local.items():
            np.savez(folder/"models"/(name+".npz"), U=dev.host(row["U"]),
                     W=dev.host(row["W"]), active=active)
            if "life" in row:
                _lifetime(folder/("lifetime-"+name+".npz"), row["life"], classes, active, n)
            meta[name] = {k: v for k, v in row.items() if k not in ("U", "W", "life")}
        save(folder/"local.json", dict(E60="final", fork_after_fixed=30, branches=meta))


def _checkpoint(folder, key, active, device):
    alt = dev.load_model(folder, key, device)
    if not np.array_equal(active, alt["active"]):
        raise ValueError("probe and main vocabulary differ")
    return alt["U"], alt["W"]


def _measured(folder, model, manifest, x, y, classes, n):
    by_step = {}
    for name, item in manifest.items():
        by_step.setdefault(item["checkpoint"], []).append(name)
    for checkpoint, names in by_step.items():
        u, w = _checkpoint(folder, checkpoint, model["active"], x.device)
        masks, raw = {}, {}
        for name in names:
            if manifest[name]["kind"] == "active":
                raw[name] = dev.host(w[:n, 10*n:] != 0.)
                masks[name] = None
            else:
                raw[name] = np.load(folder/(name+".npy"), allow_pickle=False)
                masks[name] = dev.tensor(raw[name], x.device, torch.bool)
        reports = cer_formal_interventions.measure_sets(
            u, w, model["W"], x, y, classes, n, model["active"], masks)
        for name in names:
            yield name, raw[name], reports[name]


def interventions(out, folder, model, x, y, classes, n):
    """Called only after the whole task, including local branches, is sealed."""
    manifest = read(folder/"optimization.json")["probes"]
    active = model["active"]
    with np.load(folder/"lifetime.npz", allow_pickle=False) as life:
        if not (np.array_equal(life["active"], active[10*n:]) and
                np.array_equal(life["classes"], classes)):
            raise ValueError("incorrect lifetime order")
        ever = life["active_steps"][:n] > 0
        ended = ever & ~life["final_active"][:n]
        closed = life["closed"][:n]
        last = life["last_closed_step"][:n]
    covered = np.zeros_like(ever)
    instant = np.zeros_like(ever)
    last_seen = np.zeros_like(ever)
    details = {}
    observed_events = 0
    ids = np.asarray(active[10*n:])
    for name, raw, result in _measured(folder, model, manifest, x, y, classes, n):
        item = manifest[name]
        final_indices = []
        if item["kind"] in ("closing", "last"):
            instant |= raw
            final_here = raw & (last == item["step"]) & ended
            if (last_seen & final_here).any():
                raise ArithmeticError("duplicate last closure")
            last_seen |= final_here
            final_indices = np.flatnonzero(final_here[raw]).tolist()
            observed_events += int(raw.sum())
        if raw.sum() != item["count"] or (raw & ~ever).any():
            raise ArithmeticError("snapshot does not match connection history")
        covered |= raw
        for (i, j), values in zip(zip(*np.nonzero(raw)), result["links"]["rows"], strict=True):
            if values[:2] != [classes[i], ids[j]]:
                raise ArithmeticError("intervention edge order mismatch")
        details[name] = dict(**item, **result, final_closure_indices=final_indices)
    if not np.array_equal(last_seen, ended):
        raise ArithmeticError("missing pre-update measurement at final closure")
    endpoint = cer_formal_interventions.measure(model["U"], model["W"], model["W"], x, y,
                                                classes, n, active)
    details["final"] = dict(step=None, epoch=None, kind="endpoint", **endpoint,
                            final_closure_indices=[])
    coverage = dict(ever=int(ever.sum()), observed=int(covered.sum()),
                    ended_zero=int(ended.sum()), ended_zero_observed=int((ended & covered).sum()),
                    closed_events=int(closed.sum()), observed_events=observed_events,
                    closed_edges=int((closed > 0).sum()), observed_preclose=int(instant.sum()),
                    observed_last_closure=int((last_seen & ended).sum()))
    save(out/"interventions.json", dict(coverage=coverage, snapshots=details))
    return coverage


def local_results(out, folder, model, base, pred, ids, x, y, tasks, records, detailed):
    """Evaluate paired endpoints on a single in-memory release, never select a winner."""
    classes = sum(tasks, [])
    n = len(classes)-len(tasks[-1])
    meta = read(folder/"local.json")
    reports, predictions = {"E60": base}, {"E60": pred}
    if meta["E60"] != "final" or set(meta["branches"]) != {"E90", "L60", "L90"}:
        raise ValueError("missing local comparison")
    for key in meta["branches"]:
        u, w = _checkpoint(folder, key, model["active"], x.device)
        row, sample = cer_formal_eval.evaluate(u, w, x, y, ids, classes, n, tasks=tasks,
                                               active=model["active"], records=records,
                                               diagnostics=detailed, inherited=10*n)
        np.savez_compressed(out/(key+".npz"), **sample)
        reports[key], predictions[key] = row, sample
    rows = {}
    for key, r in reports.items():
        rows[key] = dict(accuracy=r["accuracy"], Old=r["old"]["accuracy"], New=r["new"]["accuracy"],
                         OldWithin=r["old"]["within"], NewWithin=r["new"]["within"],
                         old_ce=r["old_ce"], new_ce=r["new_ce"], **r["errors"])
    pairs = {}
    for before, after in (("E60", "E90"), ("L60", "L90"), ("E60", "L60"),
                          ("E90", "L90"), ("E60", "L90")):
        a, b = predictions[before], predictions[after]
        if not all(np.array_equal(a[k], b[k]) for k in ("sample_id", "true_class")):
            raise ArithmeticError("unpaired local samples")
        truth = a["true_class"]
        old = np.isin(truth, classes[:n])
        src, dst = a["pred_class"] == truth, b["pred_class"] == truth
        changes = {k: rows[after][k]-v for k, v in rows[before].items()}
        result = dict(delta=changes)
        for group, mask in (("old", old), ("new", ~old)):
            gain = int((mask & ~src & dst).sum())
            loss = int((mask & src & ~dst).sum())
            result[group] = dict(rescued=gain, damaged=loss, net=gain-loss)
        pairs[after+"-"+before] = result
    interaction = {k: pairs["L90-L60"]["delta"][k]-pairs["E90-E60"]["delta"][k] for k in rows["E60"]}
    save(out/"local_metrics.json", reports)
    return dict(endpoints=rows, pairs=pairs, interaction=interaction)
