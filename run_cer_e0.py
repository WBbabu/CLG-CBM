"""Standalone CER CIFAR100 runner for internal development and official evaluation."""
import argparse
import json
from pathlib import Path
import platform
import random
from time import perf_counter

import numpy as np

from models.cer_e0 import (BIRTH, FULL, LEARN, INC, FROZEN, ConceptPool, carry,
                           extend_axes, fit_phase, matched_head, learn_t0, learn_active)
from utils.cer_resources import PhaseResources, measure
from utils import cer_metrics as metrics
from utils.cer_statistics import Moments
from utils.cer_stream import CifarDevStream, LocalCLIP, PREFIX
from utils.cer_config import DEFAULT_CER, resolve
from models.cer_e0 import BUDGETS


BEFORE = "before_update"


def write_json(path, data):
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)


def _train_features(stream, encoder, t):
    batches, labels = [], []
    for _, images, y in stream.batches(t, evaluation=False):
        batches.append(encoder.images(images))
        labels.append(y)
    return np.concatenate(batches), np.concatenate(labels)


def _views(f, axes, maps, active):
    """One common projection. Substitute only changed columns in each learned arm."""
    z = f @ axes.T

    def project(base, name):
        ids = active[name]
        out = base.copy()
        if len(ids):
            out[:, ids] = f @ maps[name][ids].T
        return out

    if LEARN in maps:
        learned = project(z, LEARN)
        return z, {name: learned for name in maps}
    # Identical historical directions must also use identical projections.
    # Recomputing them with a different GEMM width can change last bits.
    before = project(z, BEFORE)
    return z, {FROZEN: project(z, FROZEN), BEFORE: before, INC: project(before, INC)}


def _evaluate(stream, encoder, t, state, heads, previous, pool, maps, active, fresh, audit):
    """One independent evaluation pass for all heads, previous models and pre-update probe."""
    score_parts = {name: [] for name in heads}
    score_parts.update({"prev_" + name: [] for name in previous})
    ids, labels, sums = [], [], {}
    evidence = {name: [] for name in heads}
    lookup = {c: i for i, c in enumerate(state.classes)}
    n_old = len(state.classes) - len(stream.tasks[t])
    alignment = metrics.AlignmentAudit(audit["concept_ids"])
    for sample_ids, images, y in stream.batches(t, evaluation=True):
        ids.append(sample_ids)
        labels.append(y)
        with measure("dev_images", gpu=True):
            f = encoder.images(images)
        with measure("dev_projection"):
            z, views = _views(f, pool.axes, maps, active)
            alignment.add(z, views[INC], np.isin(y, state.classes[:n_old]))
        for name, head in heads.items():
            responses = views.get(name, z)
            with measure("dev_classification"):
                scores = head.scores(responses)
                score_parts[name].append(scores)
                if name in previous:
                    # Prefix equality with the previous branch's axes was verified
                    # at extension. No new direction enters Wminus.
                    prev = previous[name]
                    score_parts["prev_" + name].append(
                        prev.scores(responses[:, :prev.weight.shape[1]]))
            with measure("dev_contributions"):
                evidence[name].append(metrics.evidence_batch(
                    head, responses, scores, y, fresh, n_old))
                if name == BEFORE:
                    continue
                if name not in sums:
                    sums[name] = (np.zeros_like(head.weight), np.zeros_like(head.weight))
                signed, absolute = sums[name]
                for label in np.unique(y):
                    row = lookup[label]
                    parts = responses[y == label] * head.weight[row]
                    signed[row] += parts.sum(0)
                    absolute[row] += np.abs(parts).sum(0)
    labels = np.concatenate(labels)
    denom = np.array([np.sum(labels == c) for c in state.classes])
    if not denom.all():
        raise ValueError("incomplete evaluation")
    for signed, absolute in sums.values():
        signed /= denom[:, None]
        absolute /= denom[:, None]
    audit["evaluation_split"] = getattr(stream, "mode", "dev")
    audit.update(alignment.finish())
    if audit["evaluation_split"] == "official":
        for group in ("old", "new"):
            audit["test_alignment_" + group] = audit.pop("dev_alignment_" + group)
    elif not t:
        audit["dev_alignment"] = audit["dev_alignment_new"]
    return (np.concatenate(ids), labels,
            {k: np.concatenate(v) for k, v in score_parts.items()}, sums,
            {k: {field: np.concatenate([row[field] for row in batches])
                 for field in batches[0]} for k, batches in evidence.items()})


def _save_record(folder, filename, t, record, scores):
    np.savez_compressed(folder / filename, task_id=t, scores=scores, **record)


def _compare_states(folder, t, head, current, scores, old, prev, axes):
    """Same evaluation IDs and frozen directions. W- is defined only on old labels."""
    n = len(old.classes)
    ids, y = current["sample_id"], current["true_class"]
    old_mask = np.isin(y, old.classes)
    carry_head = carry(prev, head)
    # Identical old columns are copied exactly; old rows never read new words.
    old_scores = scores["Wminus"]
    inherited = np.column_stack((old_scores, scores["W0"][:, n:]))
    rec_old, old_report = metrics.predictions(ids[old_mask], y[old_mask], prev.classes,
                                              old_scores[old_mask], n)
    rec_carry, carry_report = metrics.predictions(ids, y, head.classes, inherited, n)
    _save_record(folder, "Wminus_old.npz", t, rec_old, old_scores[old_mask])
    _save_record(folder, "Wcarry.npz", t, rec_carry, inherited)
    carry_old = metrics.restrict(rec_carry, old_mask)
    current_old = metrics.restrict(current, old_mask)
    np.savez_compressed(folder / "paired_states.npz", sample_id=ids, true_class=y,
                        old_mask=old_mask, Wminus_correct_old=rec_old["pred_class"] == y[old_mask],
                        Wcarry_correct=rec_carry["pred_class"] == y,
                        W0_correct=current["pred_class"] == y)
    old_axes = axes[:prev.weight.shape[1]]
    return {
        "Wminus_old_accuracy": old_report["accuracy"], "Wminus_old_errors": old_report["errors"], "Wcarry": carry_report,
        "Wminus_to_Wcarry_old": metrics.paired(rec_old, carry_old),
        "Wcarry_to_W0_old": metrics.paired(carry_old, current_old),
        "Wcarry_to_W0_new": metrics.paired(metrics.restrict(rec_carry, ~old_mask),
                                          metrics.restrict(current, ~old_mask)),
        "Wminus_to_W0_old": metrics.paired(rec_old, current_old),
        "scale": {"Wminus": metrics.scale_audit(prev, old_scores, y, old.classes),
                  "Wcarry": metrics.scale_audit(carry_head, inherited, y, old.classes),
                  "W0": metrics.scale_audit(head, scores["W0"], y, old.classes)},
        "old_train_proxy": {
            "Wminus_OO": metrics.risk_audit(old, prev, old_axes),
            "Wcarry_all": metrics.risk_audit(old, carry_head, axes),
            "W0_OO": metrics.risk_audit(old, head.rows(n), axes),
            "W0_all": metrics.risk_audit(old, head, axes)}}


def _fit_mappings(t, x, state, old, old_maps, heads, axes, steps, device, lr=.001, alignment_weight=1.):
    """Support and raw penalty are always inherited from the frozen E0-32."""
    ref = heads["E0-32"]
    if not t:
        with measure("mapping_train_t0", gpu=True):
            head, mapped, audit = learn_t0(x, state, axes, ref, steps=steps, device=device,
                                               lr=lr, alignment_weight=alignment_weight)
        heads[LEARN] = heads[INC] = heads[FROZEN] = head
        maps = {LEARN: mapped, INC: mapped.copy(), FROZEN: mapped.copy()}
    else:
        first_new = len(old_maps[INC])
        initial = extend_axes(old_maps[INC], axes)
        frozen = extend_axes(old_maps[FROZEN], axes)
        with measure("matched_reference_heads"):
            heads[FROZEN] = matched_head(state, frozen, ref)
            heads[BEFORE] = matched_head(state, initial, ref)
        with measure("mapping_train_incremental", gpu=True):
            head, mapped, audit = learn_active(x, state, initial, ref, old, first_new,
                                               steps=steps, device=device,
                                               lr=lr, alignment_weight=alignment_weight)
        maps = {FROZEN: frozen, BEFORE: initial, INC: mapped}
        heads[INC] = head
        for name in (INC, FROZEN):
            if not np.array_equal(maps[name][:first_new], old_maps[name]):
                raise ArithmeticError(f"{name}: historical mapping changed")
        n = len(old.classes)
        if not (np.array_equal(head.weight[:n], heads[BEFORE].weight[:n]) and
                np.array_equal(head.bias[:n], heads[BEFORE].bias[:n])):
            raise ArithmeticError("new-direction update changed historical class rows")
    active = {name: np.flatnonzero(np.any(maps[name] != axes, axis=1))
              for name in (FROZEN, BEFORE)} if t else {}
    active[INC if t else LEARN] = np.asarray(audit["concept_ids"], dtype=int)
    return maps, active, audit


def _training_errors(x, y, current, heads, axes, maps, active):
    """Empirical bound check on present classes only; never used for selection."""
    counts = {name: [] for name in heads if name != BEFORE}
    for c in current.classes:
        z, views = _views(x[y == c], axes, maps, active)
        for name, values in counts.items():
            h = heads[name]
            values.append(np.mean(metrics.winner(h.scores(views.get(name, z)), h.classes) != c))
    return {k: float(np.mean(v)) for k, v in counts.items()}


def _phase(stream, encoder, t, folder, old, previous, old_maps, pool, relative, probe_steps, device,
           budgets, lr, alignment_weight):
    """All individual feature tensors are scoped to this phase."""
    folder.mkdir()
    first_new = len(pool.records)
    with measure("concept_arrival", gpu=True):
        arrivals = stream.terms(t)
        if {c for c, _, _ in arrivals} != set(stream.tasks[t]):
            raise ValueError("concept entries outside the current task")
        pool.extend(t, arrivals, encoder.text)
    fresh = np.arange(first_new, len(pool.records))
    with measure("train_images_and_loading", gpu=True):
        x, y_train = _train_features(stream, encoder, t)
    with measure("moments"):
        current = Moments.from_task(x, y_train, stream.tasks[t])
        state = current if old is None else old.merge(current)
    with measure("frozen_heads"):
        heads, ranking = fit_phase(state, pool.axes, previous, stream.tasks[t], relative, budgets)
    maps, active, audit = _fit_mappings(t, x, state, old, old_maps, heads,
                                        pool.axes, probe_steps, device, lr, alignment_weight)
    with measure("current_train_bound_check"):
        train_errors = _training_errors(x, y_train, current, heads, pool.axes, maps, active)
    del x, y_train
    with measure("dev_pass", gpu=True):
        ids, y, scores, contributions, evidence = _evaluate(
            stream, encoder, t, state, heads, previous, pool, maps, active, fresh, audit)
    with measure("diagnostics_and_export"):
        summaries, cohorts = _export(stream, t, folder, state, old, previous, heads, pool,
                                     maps, audit, ranking, current, ids, y, scores,
                                     contributions, evidence, train_errors)
    heads.pop(LEARN, None)
    heads.pop(BEFORE, None)
    persistent = {name: maps[name] for name in (INC, FROZEN)}
    resources = {
        "statistics_bytes": state.nbytes,
        "shared_text_axes_bytes": pool.axes.nbytes,
        "vocabulary_json_bytes": (folder / "concepts.json").stat().st_size,
        "vocabulary": len(pool.records), "phase_examples": int(current.counts.sum()),
        "learned_axes_bytes_per_continuing_arm": {k: a.nbytes for k, a in persistent.items()},
        "dense_heads_bytes": {k: h.weight.nbytes + h.bias.nbytes for k, h in heads.items()},
        "theoretical_sparse_bytes": {k: _sparse_bytes(h) for k, h in heads.items()},
        "sparse_formula": "FP64 value and int64 ID per support entry, int64 row pointers, FP64 bias",
        "storage_scope": "logical arrays per arm; shared T0 head counted per arm; excludes logs",
    }
    return state, heads, persistent, summaries, cohorts, resources


def _sparse_bytes(head):
    return 16 * sum(map(len, head.support)) + 8 * (2 * len(head.classes) + 1)


def _export(stream, t, folder, state, old, previous, heads, pool, maps, audit, ranking,
            current, ids, y, scores, contributions, evidence, train_errors):
    # Per-step trained rows only. Each continuing arm also stores its cumulative delta.
    np.savez_compressed(folder / "mapping_updates.npz",
                        **{name: matrix[audit["concept_ids"]] for name, matrix in maps.items()},
                        concept_ids=np.asarray(audit["concept_ids"], dtype=int))
    if not t:
        np.save(folder / "learned_axes.npy", maps[LEARN])
    write_json(folder / "concepts.json", pool.records)
    write_json(folder / "birth_ranking.json", {
        str(c): {"ordered_ids": order.tolist(), "signed_scores": values.tolist()}
        for c, (order, values) in ranking.items()})
    np.savez_compressed(folder / "state.npz", classes=state.classes, counts=state.counts,
                        means=state.means, second=state.second, axes=pool.axes)
    n_old = len(old.classes) if old is not None else 0
    summaries, cohorts, records = {}, {}, {}
    geometry = metrics.RepresentationAudit(state, pool.axes)
    t0_geometry = None
    birth = {c: i for i, labels in enumerate(stream.tasks[:t+1]) for c in labels}
    concept_birth = np.array([r["born"] for r in pool.records])
    for name, head in heads.items():
        if name == BEFORE:
            continue
        sub = folder / name
        sub.mkdir()
        axes = maps.get(name, pool.axes)
        pred, report = metrics.predictions(ids, y, head.classes, scores[name], n_old)
        records[name] = pred
        _save_record(sub, "W0.npz", t, pred, scores[name])
        if name in (INC, FROZEN):
            changed = np.flatnonzero(np.any(axes != pool.axes, axis=1))
            np.savez_compressed(sub / "mapping.npz", ids=changed, directions=axes[changed])
        signed, absolute = contributions[name]
        np.savez_compressed(sub / "head.npz", classes=head.classes, weight=head.weight,
                            bias=head.bias, mean_signed=signed, mean_absolute=absolute)
        np.savez_compressed(sub / "new_evidence.npz", sample_id=ids, **evidence[name])
        write_json(sub / "support.json", {"ids": head.support, "fits": head.fit})
        train_risk = metrics.risk_audit(current, head, axes)
        train_risk["actual_current_train_error"] = train_errors[name]
        train_risk["slack"] = train_risk["error_bound"] - train_errors[name]
        if train_risk["slack"] < -1e-8:
            raise ArithmeticError("training error exceeds its relative risk bound")
        late = concept_birth[None, :] > np.array([birth[c] for c in head.classes])[:, None]
        with measure("representation_geometry"):
            if name in maps and t0_geometry is not None:
                representation = t0_geometry
            elif name in maps:
                representation = metrics.RepresentationAudit(state, axes).report(head)
                if not t:
                    t0_geometry = representation
            else:
                representation = geometry.report(head)
        diag = {"current_train_risk": train_risk,
                "all_seen_train_risk": metrics.risk_audit(state, head, axes),
                "concepts": metrics.concept_audit(head, pool.records, signed, absolute, t, n_old),
                "new_evidence": metrics.evidence_report(evidence[name], pred, head.classes, n_old),
                "representation": representation,
                "post_birth_absolute_contribution": (absolute * late).sum(1).tolist(),
                "post_birth_signed_contribution": (signed * late).sum(1).tolist(),
                "weight_bias_bytes": head.weight.nbytes + head.bias.nbytes,
                "support_int64_bytes": sum(map(len, head.support)) * 8,
                "theoretical_sparse_bytes": _sparse_bytes(head)}
        if t:
            diag["states"] = _compare_states(
                sub, t, head, pred, {"Wminus": scores["prev_" + name], "W0": scores[name]},
                old, previous[name], axes)
        else:
            diag["scale"] = metrics.scale_audit(head, scores[name], y, ())
        write_json(sub / "diagnostics.json", diag)
        write_json(sub / "accuracy.json", report)
        cohorts[name] = metrics.cohort_row(head.classes, scores[name], y, stream.tasks[:t+1])
        summaries[name] = report
    pairs = {}
    fixed = [k for k in heads if k.startswith("E0-") and k[3:].isdigit()]
    baselines = ([(BIRTH, FULL)] + [(BIRTH, k) for k in fixed] +
                 list(zip(fixed, fixed[1:])) +
                 [("E0-32", FROZEN), (FROZEN, INC), ("E0-32", INC)])
    if not t:
        baselines.append(("E0-32", LEARN))
        before = "E0-32"
        audit["before_accuracy"] = summaries[before]
    else:
        before = BEFORE
        record, accuracy = metrics.predictions(ids, y, state.classes, scores[BEFORE], n_old)
        records[BEFORE] = record
        _save_record(folder / INC, "before_update.npz", t, record, scores[BEFORE])
        np.savez_compressed(folder / INC / "before_evidence.npz", sample_id=ids,
                            **evidence[BEFORE])
        audit["before_accuracy"] = accuracy
        audit["before_scale"] = metrics.scale_audit(heads[BEFORE], scores[BEFORE], y, old.classes)
        audit["before_evidence"] = metrics.evidence_report(evidence[BEFORE], record, state.classes, n_old)
        if not np.array_equal(record["pred_old_only"], records[INC]["pred_old_only"]):
            raise ArithmeticError("old-only predictions changed during incremental mapping step")
        baselines.append((BEFORE, INC))
    for left, right in baselines:
        pairs[left + "_to_" + right] = metrics.paired_groups(
            records[left], records[right], state.classes, n_old)
    audit["immediate"] = pairs[before + "_to_" + INC]
    audit["after_accuracy"] = summaries[INC]
    write_json(folder / "mapping_probe.json", audit)
    write_json(folder / "paired.json", pairs)
    return summaries, cohorts


def run_stream(stream, encoder, output, relative=1e-3, probe_steps=20, device="cpu",
               metadata=None, stop_after_task=None, budgets=BUDGETS, lr=.001,
               alignment_weight=1., effective=None):
    """Consume an ordered provider. Never reload evaluation artifacts into the learner."""
    final = len(stream.tasks) - 1
    last = final if stop_after_task is None else stop_after_task
    if not 0 <= last <= final:
        raise ValueError(f"stop_after_task must be within [0, {final}]")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    scope = ("official_test_evaluation_only" if getattr(stream, "mode", "dev") == "official"
             else "train_internal_development_only")
    if effective is not None:
        write_json(root / "effective_config.json", {**effective, "tasks": stream.tasks,
                                                   "stop_after_task": last, "device": device})
    write_json(root / "protocol.json", {"scope": scope,
               "task_sizes": list(map(len, stream.tasks)), "relative_lambda": relative,
               "stop_after_task": last, "partial": last != final,
               "final_task": final, "matrix": [FULL, BIRTH, *[f"E0-{k}" for k in budgets],
                                                LEARN, INC, FROZEN],
               "pair_direction": "left_to_right: positive means right improved",
               "compute": {"encoders_and_mapping": device, "statistics_ranking_ridge_svd": "cpu",
                           "prediction_metrics": "cpu", "math_dtype": "float64"},
               "probe_steps": probe_steps, "probe_lr": lr, "alignment_weight": alignment_weight,
               "device": device, "tie_rule": "lowest original class ID", "prompt": PREFIX,
               "meta": metadata})
    pool = ConceptPool()
    old, previous, old_maps = None, {}, {}
    accuracy, rows = {}, {}
    for t in range(last + 1):
        folder = root / f"T{t}"
        with PhaseResources(device) as timer:
            old, previous, old_maps, summary, cohort, resources = _phase(
                stream, encoder, t, folder, old, previous, old_maps,
                pool, relative, probe_steps, device, budgets, lr, alignment_weight)
        resources.update(timer.report())
        write_json(folder / "resources.json", resources)
        print(f"T{t} exported in {timer.wall:.2f}s", flush=True)
        for name in summary:
            accuracy.setdefault(name, []).append(summary[name])
            rows.setdefault(name, []).append(cohort[name])
    result = {name: {"summary": metrics.summarize(stages),
                     "cohorts": metrics.trajectory(rows[name]),
                     "class_matrices_percent": metrics.class_matrices(rows[name]),
                     "per_task": stages}
              for name, stages in accuracy.items()}
    ref = result[BIRTH]
    for name, item in result.items():
        if name == LEARN:
            continue
        comparison = []
        for t, stage in enumerate(item["per_task"][1:], 1):
            idx = t - 1
            less = (ref["cohorts"]["all"]["stages"][idx]["forgetting_pp"]
                    - item["cohorts"]["all"]["stages"][idx]["forgetting_pp"])
            improvement = stage["old"]["accuracy"] - ref["per_task"][t]["old"]["accuracy"]
            comparison.append({"task": t, "less_forgetting_pp": less,
                               "relative_old_accuracy_pp": improvement})
        item["vs_full_birth"] = comparison
    for name, item in result.items():
        item["partial_run"] = last != final
        item["last_evaluated_task"] = len(item["per_task"]) - 1
        item["t0_only_probe"] = name == LEARN
    write_json(root / "summary.json", result)
    write_json(root / "completion.json", {"completed_tasks": list(range(last+1)),
               "status": "partial" if last != final else "complete",
               "scope": scope})
    return result


def validate_device(device):
    """CUDA indices are local to the process after CUDA_VISIBLE_DEVICES."""
    if device == "cpu":
        return
    import torch
    if not torch.cuda.is_available():
        raise ValueError(f"{device} requested but CUDA is unavailable")
    count = torch.cuda.device_count()
    index = device.partition(":")[2]
    if index and int(index) >= count:
        raise ValueError(f"{device} out of range: {count} visible CUDA device(s); "
                         "use logical indices after CUDA_VISIBLE_DEVICES")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new run directory")
    parser.add_argument("--config", type=Path, help="official JSON (omit for B30-I5 dev)")
    parser.add_argument("--cer-config", type=Path, default=DEFAULT_CER)
    parser.add_argument("--split", choices=("dev", "official"), default="dev")
    parser.add_argument("--prefix")
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--stop-after-task", type=int, help="inclusive final task")
    parser.add_argument("--convergence", action="store_true", help="dev-only continuous mapping probes")
    parser.add_argument("--probe-steps", nargs="+", type=int, metavar="N",
                        help="strictly increasing checkpoints including 0 and 20 (default through 1000)")
    parser.add_argument("--carry-step", type=int, help="checkpoint inherited by the next task (default 20)")
    parser.add_argument("--t0-steps", type=int)
    parser.add_argument("--inc-steps", type=int)
    args = parser.parse_args()
    if args.convergence:
        from utils.cer_budget import probe_schedule
        try:
            args.probe_steps, args.carry_step = probe_schedule(args.probe_steps, args.carry_step)
        except ValueError as exc:
            parser.error(str(exc))
    elif args.probe_steps is not None or args.carry_step is not None:
        parser.error("--probe-steps and --carry-step require --convergence")
    budgets = [v for v in (args.t0_steps, args.inc_steps) if v is not None]
    if args.convergence or budgets:
        if args.split != "dev" or min(budgets, default=0) < 0 or (args.convergence and budgets):
            parser.error("budget runs require dev and nonnegative budgets, separate from --convergence")
    cfg = resolve(args.config, args.cer_config, args.split, device=args.device,
                  prefix=args.prefix, seed=args.seed, batch_size=args.batch_size)
    p = cfg["protocol"]
    if args.stop_after_task is not None and not 0 <= args.stop_after_task < len(p["task_sizes"]):
        parser.error("stop-after-task outside selected protocol")
    if args.output.exists():
        parser.error("choose a new output directory, existing results are never overwritten")
    try:
        validate_device(p["device"])
    except ValueError as exc:
        parser.error(str(exc))
    seeds = p["seed"]
    if len(seeds) > 1:
        args.output.mkdir(parents=True, exist_ok=False)
    for seed in seeds:
        output = args.output if len(seeds) == 1 else args.output / f"seed_{seed}"
        run_seed(args, {**cfg, "protocol": {**p, "seed": seed}}, output)


def run_seed(args, cfg, output):
    p, alg = cfg["protocol"], cfg["algorithm"]
    seed, device, batch = p["seed"], p["device"], p["batch_size"]
    import torch
    import torchvision
    import scipy
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    use_cuda = device.startswith("cuda")
    if use_cuda:
        torch.cuda.synchronize(device)
    setup_start = perf_counter()
    stream = CifarDevStream(args.data_root, Path(__file__).parent / "data/cifar100",
                            batch, seed, p["task_sizes"], p["shuffle"], args.split, p["num_workers"])
    if tuple(map(len, stream.tasks)) != p["task_sizes"]:
        raise ValueError("unexpected task sizes")
    load_start = perf_counter()
    encoder = LocalCLIP(args.checkpoint, device, batch)
    if use_cuda:
        torch.cuda.synchronize(device)
    load_seconds = perf_counter() - load_start
    metadata = {"protocol": f"CIFAR100 B{p['init_cls']}-I{p['increment']} {args.split}", "seed": seed,
                "split_setup_s": load_start - setup_start, "clip_load_s": load_seconds,
                "python": platform.python_version(), "cuda_build": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(device) if use_cuda else None,
                "split": "400/100 train internal" if args.split == "dev" else "500 train / 100 official test",
                "batch_size": batch, "model": "ViT-B/16",
                "checkpoint": str(args.checkpoint), "numpy": np.__version__,
                "torch": torch.__version__, "torchvision": torchvision.__version__,
                "scipy": scipy.__version__}
    effective = {**cfg, "data_root": str(args.data_root.resolve()),
                 "checkpoint": str(args.checkpoint.resolve()), "output": str(output.resolve()),
                 "train_per_class": 400 if args.split == "dev" else 500,
                 "evaluation_per_class": 100, "partition_rng": "RandomState(seed + original ID)"}
    runner = run_stream
    if args.convergence or args.t0_steps is not None or args.inc_steps is not None:
        from functools import partial
        from utils.cer_budget import run_budget
        runner = partial(run_budget, local=args.convergence, t0=args.t0_steps, inc=args.inc_steps,
                         checkpoints=args.probe_steps, carry_step=args.carry_step)
    runner(stream, encoder, output, device=device, metadata=metadata, effective=effective,
               relative=alg["ridge_relative"], probe_steps=alg["mapping_steps"],
               budgets=alg["concept_budgets"], lr=alg["mapping_lr"],
               alignment_weight=alg["alignment_weight"],
               stop_after_task=args.stop_after_task)
    print(f"CER summaries: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
