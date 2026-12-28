"""Dev-only duration study. Only one inherited trajectory per output directory."""
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from models.cer_e0 import (ConceptPool, MappingObjective, active_concepts,
                           extend_axes, fit_head, matched_head)
from utils import cer_metrics as metrics
from utils.cer_resources import PhaseResources, measure
from utils.cer_statistics import Moments, rank_concepts

DEFAULT_PROBES = (0, 20, 50, 100, 200, 300, 500, 750, 1000)
REFERENCE = 20


def probe_schedule(checkpoints=None, carry_step=None):
    points = DEFAULT_PROBES if checkpoints is None else tuple(checkpoints)
    carry = REFERENCE if carry_step is None else carry_step
    if (not points or points[0] != 0 or REFERENCE not in points
            or any(type(k) is not int for k in points)
            or any(a >= b for a, b in zip(points, points[1:]))):
        raise ValueError("probe steps must strictly increase from 0 and include 20")
    if type(carry) is not int or carry not in points:
        raise ValueError("carry step must be one of the probe steps")
    return points, carry


def comparisons(points, carry):
    pairs = set(zip(points, points[1:]))
    for anchor in (REFERENCE, carry):
        if anchor in points:
            if points[0] == 0 and anchor:
                pairs.add((0, anchor))
            pairs.update((anchor, k) for k in points if k > anchor)
    return sorted(pairs)


def trend(start, end, updates):
    """Updates a+1..b use gradients at states a..b-1. Losses use states a and b."""
    out = {"updates": len(updates), "dev_delta_pp": end["accuracy"] - start["accuracy"],
           "train_delta_pp": end["train_accuracy"] - start["train_accuracy"]}
    for group in ("old", "new"):
        out[group + "_delta_pp"] = (end[group]["accuracy"] - start[group]["accuracy"]
                                    if start[group] is not None else None)
    if not updates:
        return out
    for key in ("total", "ridge"):
        initial = start["objective"][key]
        drop = initial - end["objective"][key]
        out[key + "_relative_drop"] = drop / abs(initial) if initial else None
        out[key + "_drop_per_update"] = drop / len(updates)
    for key in ("grad_cls_l2", "grad_align_l2", "grad_total_l2", "normalized_l2", "mean_step_deg"):
        values = [u[key] for u in updates]
        out[key] = dict(first=values[0], last=values[-1], mean=average(values),
                        change=values[-1] - values[0])
    out["net_rotation_delta_deg"] = end["mean_angle"] - start["mean_angle"]
    return out


def save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)


def average(values):
    return float(np.mean(values)) if values is not None and len(values) else None


def conflict(cls, align):
    a, b = cls.norm(dim=1), align.norm(dim=1)
    valid = (a > 1e-12) & (b > 1e-12)
    dot = (cls * align).sum(1)
    denom = cls.norm() * align.norm()
    cosine = float((dot.sum()/denom).clamp(-1, 1)) if min(cls.norm(), align.norm()) > 1e-12 else None
    rate = float((dot[valid] < 0).double().mean()) if valid.any() else None
    return dict(gradient_cosine=cosine, conflict_fraction=rate, valid_rows=int(valid.sum()))


def motion(prev, trial, final, origin, path):
    tangent = trial - (trial*prev).sum(1, keepdim=True)*prev
    angle = torch.rad2deg(torch.atan2(tangent.norm(dim=1), (trial*prev).sum(1)))
    path.add_(angle)
    values = torch.stack(((trial-prev).norm(), (trial-final).norm(), (final-prev).norm(),
                          tangent.norm(dim=1).mean(), angle.mean(), angle.max(), path.mean(),
                          torch.rad2deg(torch.acos((final*origin).sum(1).clamp(-1, 1))).mean(),
                          (final.norm(dim=1)-1).abs().max()))
    if not torch.isfinite(values).all():
        raise ArithmeticError("nonfinite mapping displacement")
    return dict(zip(("adam_l2", "projection_l2", "normalized_l2", "mean_tangent_l2",
                     "mean_step_deg", "max_step_deg", "mean_path_deg", "mean_net_deg",
                     "max_unit_error"), values.tolist()))


def optimize(x, stats, initial, ref, ids, points, device, lr, beta):
    # The next pre-update objective is exactly the previous post-update objective.
    snapshots, history = {}, []
    if not len(ids):
        return {k: (initial[ids], [], [], None) for k in points}, history
    obj = MappingObjective(x, stats, initial, ref, ids, device)
    raw = torch.nn.Parameter(obj.reference.clone())
    adam = torch.optim.Adam([raw], lr=lr)
    path = raw.new_zeros(len(ids))
    selected = set(points)
    last = points[-1]
    for k in range(last+1):
        if k in selected:
            with torch.no_grad():
                # Store only the mutable rows. Historical and inactive rows are shared read-only.
                mapped = normalize(raw, dim=1).cpu().numpy() if k else initial[ids]
                sims = torch.cat(list(obj.alignment(raw)))
        if k == last:
            with torch.no_grad():
                loss = dict(ridge=float(obj.regression(raw)), alignment=float(sims.mean()))
        else:
            grad = obj.backward(raw, beta, trace=True)
            loss = {name: grad.pop(name) for name in ("ridge", "alignment")}
        loss["total"] = loss["ridge"] + beta*(1-loss["alignment"])
        if not np.isfinite(list(loss.values())).all():
            raise ArithmeticError("nonfinite mapping objective")
        if k in selected:
            snapshots[k] = (mapped, sims.tolist(), path.tolist(), loss)
        if k:
            history[-1]["post"] = loss
        if k == last:
            break
        prev = raw.detach().clone()
        adam.step()
        with torch.no_grad():
            trial = raw.clone()
            raw.copy_(normalize(raw, dim=1))
            history.append(dict(step=k+1, pre=loss, lr=adam.param_groups[0]["lr"],
                                **grad, **conflict(*obj.components),
                                **motion(prev, trial, raw, obj.reference, path)))
    return snapshots, history


def evaluate(folder, head, axes, ids, train_sim, path, dev, old_n, raw_axes, initial,
             x, train_y, loss):
    folder.mkdir()
    samples, f, y = dev
    # Same two projection blocks as P1A (historical edits, then current edits).
    def project(features):
        z = features @ raw_axes.T
        old = np.flatnonzero(np.any(initial != raw_axes, axis=1))
        if len(old):
            z[:, old] = features @ initial[old].T
        if len(ids):
            z[:, ids] = features @ axes[ids].T
        return z

    audit = metrics.AlignmentAudit(ids)
    scores = []
    signed = np.zeros_like(head.weight)
    absolute = np.zeros_like(head.weight)
    for batch, labels in zip(f, y):
        z = project(batch)
        audit.add(batch @ raw_axes.T, z, np.isin(labels, head.classes[:old_n]))
        scores.append(head.scores(z))
        for label in np.unique(labels):
            row = head.classes.index(int(label))
            terms = z[labels == label]*head.weight[row]
            signed[row] += terms.sum(0)
            absolute[row] += abs(terms).sum(0)
    scores, y = np.concatenate(scores), np.concatenate(y)
    denom = np.array([(y == label).sum() for label in head.classes])[:, None]
    rec, report = metrics.predictions(samples, y, head.classes, scores, old_n)
    rec["rival_score"] = rec["true_score"]-rec["top1_margin"]
    report["wrong"] = len(y)-report["correct"]
    np.savez_compressed(folder/"predictions.npz", **rec, scores=scores)
    changed = np.flatnonzero(np.any(axes != raw_axes, axis=1))
    np.savez_compressed(folder/"model.npz", ids=changed, directions=axes[changed],
                        weight=head.weight, bias=head.bias, classes=head.classes,
                        mean_signed=signed/denom, mean_absolute=absolute/denom)
    sim = (axes[ids]*raw_axes[ids]).sum(1).clip(-1, 1)
    angle = np.degrees(np.arccos(sim))
    aligned = audit.finish()
    # Chunk current training accuracy to avoid an N x vocabulary training buffer.
    pred = np.concatenate([metrics.winner(head.scores(project(x[i:i+512])), head.classes)
                           for i in range(0, len(x), 512)])
    compact = dict(train_accuracy=float(100*np.mean(pred == train_y)),
                   accuracy=report["accuracy"], old=report["old"], new=report["new"],
                   errors=report["errors"], objective=loss, mean_angle=average(angle),
                   max_angle=float(angle.max()) if len(angle) else None,
                   angle_p50_p90_p95=np.percentile(angle, [50,90,95]).tolist() if len(angle) else [],
                   train_alignment=average(train_sim),
                   **{key: average(value) for key, value in aligned.items()})
    save(folder/"diagnostics.json", dict(report=report, summary=compact, fits=head.fit,
         weight_norms=np.linalg.norm(head.weight, axis=1).tolist(), bias=head.bias.tolist(),
         direction_cosine=sim.tolist(), angles=angle.tolist(), cumulative_degrees=path,
         train_alignment=train_sim, **aligned))
    return rec, report, compact, scores


def phase(stream, encoder, t, folder, pool, old, prior, points, carry_step, device, lr, beta, relative):
    folder.mkdir()
    n = len(old.classes) if old else 0
    first = len(pool.records)
    labels = tuple(stream.tasks[t])
    with measure("train_encode", gpu=True):
        arrivals = stream.terms(t)
        if {c for c, _, _ in arrivals} != set(labels):
            raise ValueError("concept sources must match the arriving classes")
        pool.extend(t, arrivals, encoder.text)
        batches = [(encoder.images(images), y) for _, images, y in stream.batches(t, False)]
        x, train_y = (np.concatenate(v) for v in zip(*batches))
        del batches
    with measure("statistics_and_support"):
        cur = Moments.from_task(x, train_y, labels)
        state = old.merge(cur) if old else cur
        ranks = rank_concepts(state, pool.axes, labels)
        if len(pool.axes) < 32:
            raise ValueError("32 directions required")
        support = (prior[0].support if prior else ()) + tuple(
            tuple(map(int, ranks[c][0][:32])) for c in labels)
        ref = fit_head(state, pool.axes, support, relative)
        initial = extend_axes(prior[1], pool.axes) if prior else pool.axes.copy()
        ids, meta = active_concepts(ref, n, first)
    with measure("mapping", gpu=True):
        snaps, history = optimize(x, state, initial, ref, ids, points, device, lr, beta)
    save(folder/"steps.json", history)
    zeros = [c for c, v in meta["per_new_class"].items() if not v["learnable"]]
    save(folder/"support.json", dict(**meta, active=ids.tolist(), zero_classes=zeros,
         support=support, classes=state.classes, inherited_classes=n, carry_step=carry_step,
         skipped_no_active=not len(ids), actual_updates=len(history)))
    save(folder/"concepts.json", pool.records)
    np.savez_compressed(folder/"state.npz", means=state.means, counts=state.counts,
                        second=state.second, axes=pool.axes)
    with measure("dev_encode", gpu=True):
        dev_batches = [(i, encoder.images(images), y) for i, images, y in stream.batches(t, True)]
        sample, features, truth = zip(*dev_batches)
        dev = np.concatenate(sample), features, truth
    records, reports, summary = {}, {}, {}
    for k in points:
        mapped, sims, path, loss = snaps.pop(k)
        axes = initial.copy()
        axes[ids] = mapped
        if not np.array_equal(initial[:first], axes[:first]):
            raise ArithmeticError("historical directions changed")
        with measure("refit"):
            head = matched_head(state, axes, ref)
        if k == points[0]:
            base = head
        if not (np.array_equal(base.weight[:n], head.weight[:n]) and
                np.array_equal(base.bias[:n], head.bias[:n])):
            raise ArithmeticError("historical classifier changed during mapping")
        with measure("evaluate_export"):
            records[k], reports[k], summary[k], scores = evaluate(
                folder/f"step_{k}", head, axes, ids, sims, path, dev, n, pool.axes,
                initial, x, train_y, loss)
        summary[k]["last_update"] = history[k-1] if history and k else None
        summary[k]["active"] = len(ids)
        if k == carry_step:
            inherited = head, axes
            carried_scores = scores
    pairs, trends = {}, {}
    for a, b in comparisons(points, carry_step):
        group = metrics.paired_groups(records[a], records[b], state.classes, n)
        group["error_delta"] = {key: count-reports[a]["errors"][key]
                                for key, count in reports[b]["errors"].items()}
        key = f"{a}_to_{b}"
        pairs[key] = group
        trends[key] = trend(summary[a], summary[b], history[a:b])
    save(folder/"trends.json", trends)
    save(folder/"paired.json", pairs)
    save(folder/"summary.json", summary)
    cohort = metrics.cohort_row(state.classes, carried_scores,
                                np.concatenate(truth), stream.tasks[:t+1])
    return state, inherited, reports[carry_step], cohort, summary, pairs, trends


def run_budget(stream, encoder, output, *, local, t0=None, inc=None, device="cpu",
               checkpoints=None, carry_step=None,
               metadata=None, effective=None, relative=.001, probe_steps=20,
               budgets=(16,32,64), lr=.001, alignment_weight=1., stop_after_task=None):
    final = len(stream.tasks)-1
    last = final if stop_after_task is None else stop_after_task
    if getattr(stream, "mode", "dev") != "dev" or not 0 <= last <= final:
        raise ValueError("development tasks only")
    if local and (t0 is not None or inc is not None):
        raise ValueError("local probes and independent budgets are mutually exclusive")
    if local:
        checkpoints, carry_step = probe_schedule(checkpoints, carry_step)
        base = later = carry_step
    else:
        if checkpoints is not None or carry_step is not None:
            raise ValueError("probe settings require local convergence mode")
        base, later = [probe_steps if k is None else k for k in (t0, inc)]
    if min(base,later) < 0 or 32 not in budgets:
        raise ValueError("invalid mapping budget")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    config = dict(mode="local" if local else "trajectory", t0_steps=base, inc_steps=later,
                  checkpoints=checkpoints, carry_step=carry_step, early_stopping=False,
                  reference_step=REFERENCE if local else None, budget=32, device=device,
                  ridge_relative=relative, mapping_lr=lr, alignment_weight=alignment_weight,
                  tasks=stream.tasks, stop_after_task=last, metadata=metadata,
                  configured=effective, split="dev", aggregate_scope="inherited checkpoints only")
    config["ridge_scope"] = "affected classifier rows only, moments over all seen classes"
    save(root/"effective_config.json", config)
    pool = ConceptPool()
    state = prior = None
    stages, cohorts, summaries, pairs, resources, trends = [], [], [], [], [], []
    for t in range(last+1):
        step = later if t else base
        points = checkpoints if local else (step,)
        folder = root/f"T{t}"
        with PhaseResources(device) as timer:
            state, prior, report, cohort, summary, paired, intervals = phase(
                stream, encoder, t, folder, pool, state, prior, points, step,
                device, lr, alignment_weight, relative)
        resources.append(dict(timer.report(), task_output_bytes=sum(
            f.stat().st_size for f in folder.rglob("*") if f.is_file())))
        stages.append(report)
        cohorts.append(cohort)
        summaries.append(summary)
        trends.append(intervals)
        pairs.append(paired)
        print(f"T{t}/{last} carry={step} " + " ".join(
            f"{k}={summary[k]['accuracy']:.2f}" for k in points) + f" {timer.wall:.1f}s", flush=True)
    result = dict(summary=metrics.summarize(stages), cohorts=metrics.trajectory(cohorts),
                  class_matrices_percent=metrics.class_matrices(cohorts), per_task=stages,
                  inherited_steps=[base]+[later]*last, partial_run=last != final)
    save(root/"summary.json", result)
    save(root/"checkpoints.json", summaries)
    save(root/"trends.json", trends)
    save(root/"paired.json", pairs)
    save(root/"resources.json", resources)
    save(root/"completion.json", dict(last_task=last, partial=last != final))
    return result
