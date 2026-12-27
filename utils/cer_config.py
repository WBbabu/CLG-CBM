"""Resolve the official protocol independently from the CER algorithm."""
import json
import math
import re
from pathlib import Path

DEFAULT_CER = Path(__file__).resolve().parents[1] / "exps/cer_cbm.json"
DEV = dict(dataset="cifar100", shuffle=True, init_cls=30, increment=5, seed=[1993],
           batch_size=64, num_workers=0, model_size="ViT-B/16", model_type="clip",
           memory_size=0, device=["cpu"], prefix="CER")
ALGORITHM = {"concept_budgets", "ridge_relative", "mapping_steps", "mapping_lr", "alignment_weight"}


def task_sizes(initial, step, total):
    if any(type(i) is not int or i <= 0 for i in (initial, step, total)) or initial > total:
        raise ValueError("invalid initial, increment or class count")
    return (initial,) + tuple(min(step, total-i) for i in range(initial, total, step))


def _read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate config field {key}")
            result[key] = value
        return result
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("expected JSON object")
    return data


def _reason(key):
    if key.startswith("FB_") or key in ("epochs", "lr", "milestones"):
        return "Official optimizer and schedule replaced by CER mapping and analytic fitting"
    if key in ("pool", "sg_num", "division_power", "regularizer", "sim"):
        return "No Gateway, pseudo-feature replay or official regularizer"
    return "Outside CER protocol whitelist; official model or runner option"


def resolve(config, cer_config, split, **cli):
    alg = _read(cer_config)
    if set(alg) != ALGORITHM:
        raise ValueError(f"unexpected or missing CER keys: {set(alg) ^ ALGORITHM}")
    budgets = alg["concept_budgets"]
    if (not isinstance(budgets, list) or len(budgets) != 3 or
            any(type(k) is not int for k in budgets) or not 0 < budgets[0] < budgets[1] == 32 < budgets[2]):
        raise ValueError("three increasing budgets centered on the matched 32 arm required")
    for key in ALGORITHM - {"concept_budgets"}:
        v = alg[key]
        if (type(v) not in (int, float) or not math.isfinite(v) or v < 0 or
                (v == 0 and key != "alignment_weight") or
                (key == "mapping_steps" and type(v) is not int)):
            raise ValueError(f"invalid {key}")
    raw = _read(config) if config else DEV
    if ALGORITHM.intersection(raw) or set(DEV) - set(raw):
        raise ValueError("conflicting CER options or incomplete official protocol")
    overrides = {k: v for k, v in cli.items() if v is not None}
    if overrides.keys() - {"prefix", "device", "seed", "batch_size"}:
        raise ValueError("unsupported override")
    p = {key: raw[key] for key in DEV}
    p.update(overrides)
    if (p["dataset"] != "cifar100" or p["model_size"] != "ViT-B/16" or
            p["model_type"] != "clip" or p["memory_size"] != 0 or type(p["shuffle"]) is not bool):
        raise ValueError("requires cifar100, clip ViT-B/16, zero memory and boolean shuffle")
    for key in ("batch_size", "num_workers"):
        if type(p[key]) is not int or p[key] < int(key == "batch_size"):
            raise ValueError(f"invalid {key}")
    total = raw.get("total_classes", 100 if config else 50)
    if split not in ("dev", "official") or total > 100 or (split == "official" and total != 100):
        raise ValueError("official evaluation requires a full CIFAR100 protocol")
    sizes = task_sizes(p["init_cls"], p["increment"], total)
    seeds = p["seed"] if isinstance(p["seed"], list) else [p["seed"]]
    if (not seeds or any(type(s) is not int or not 0 <= s <= 2**32-100 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("invalid or duplicate seeds")
    devices = p["device"] if isinstance(p["device"], list) else [p["device"]]
    if len(devices) != 1:
        raise ValueError("single-device runner: specify --device for a multi-device list")
    d = str(devices[0])
    d = "cpu" if d == "-1" else "cuda:" + d if d.isdecimal() else d
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", d):
        raise ValueError("invalid device")
    ignored = {k: {"value": v, "reason": _reason(k)} for k, v in raw.items()
               if k not in DEV and k != "total_classes"}
    p.update(device=d, seed=seeds, total_classes=total, task_sizes=sizes, split=split)
    return dict(protocol=p, algorithm=alg, overrides=overrides, ignored=ignored,
                official_source=str(Path(config).resolve()) if config else "builtin B30-I5 development",
                cer_source=str(Path(cer_config).resolve()),
                overridden_values={k: raw[k] for k in overrides})
