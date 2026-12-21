"""Same-forward, paired top-1 diagnostics. Rates in [0,1], errors in counts."""
import json
import logging

import torch
from torch.nn import functional as F


def rate(mask, group):
    return mask[group].float().mean().item() if group.any() else None


def summarize(batches, known, task, history):
    labels = torch.cat([y for y, _, _, _ in batches])
    info = torch.cat([v for _, _, v, _ in batches])
    keys = ("p01_max", "p02_max", "p03_max", "p01_norm", "p02_norm", "p03_norm",
            "alpha", "usage", "aux_std")
    logging.info("STRIDE task=%d means=%s", task, json.dumps(dict(zip(keys, info.mean(0).tolist()))))
    old = labels < known
    results = {}
    for name in batches[0][1]:
        scores = torch.cat([v[name] for _, v, _, _ in batches])
        pred = torch.cat([p[name] for _, _, _, p in batches])
        logging.info("STRIDE task=%d view=%s top1=%s", task, name, json.dumps(pred.tolist()))
        correct = pred == labels
        if name == "unity":
            base, ref = pred, correct
        prob = scores.softmax(1).amax(1)
        bins = (prob * 15).long().clamp_max(14)
        ece = torch.zeros(15).scatter_add_(0, bins, prob - correct.float()).abs().sum() / len(labels)
        curve = history.setdefault(name, {})
        curve[task] = correct.float().mean().item()
        row = dict(overall=curve[task], old=rate(correct, old), new=rate(correct, ~old),
                   average=sum(curve.values()) / len(curve), final=curve[max(curve)],
                   nll=F.cross_entropy(scores, labels).item(), ece=ece.item(),
                   old_to_new=int((old & (pred >= known)).sum()),
                   new_to_old=int((~old & (pred < known)).sum()),
                   old_within=int((old & (pred < known) & ~correct).sum()),
                   new_within=int((~old & (pred >= known) & ~correct).sum()))
        for key, mask in (("all", torch.ones_like(old)), ("old", old), ("new", ~old)):
            rescue = int((mask & correct & ~ref).sum())
            regression = int((mask & ~correct & ref).sum())
            row[key + "_paired"] = dict(rescue=rescue, regression=regression,
                                        net=rescue-regression, flip_rate=rate(pred != base, mask),
                                        delta=(rescue-regression)/int(mask.sum()) if mask.any() else None)
        results[name] = row
        if name == "full":
            flips = int((pred != base).sum())
        logging.info("STRIDE task=%d view=%s %s", task, name, json.dumps(row))
    return results, len(labels), int(info[:, 7].sum()), flips
