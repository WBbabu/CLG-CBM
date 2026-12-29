"""One command per independent CER-P1 trajectory. No candidate probes or P6."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import platform
from uuid import uuid4

import numpy as np
import torch

from models import cer_formal
from models.cer_joint_train import BATCH, L1, L2, LR
from utils import cer_formal_eval as evaluation
from utils import cer_formal_competition as competition
from utils import cer_formal_study as study
from utils import cer_proxy_device as dev
from utils import cer_proxy_io as io
from utils.cer_config import _read
from utils.cer_formal_stream import Cifar, schedule
from utils.cer_four_io import digest, save
from utils.cer_snapshot import read


BASE = Path(__file__).resolve().parent
DEFAULT = BASE / "exps/cer_50,5_cifar100.json"
PATHS = ("data_root", "concept_dir", "checkpoint", "output")
STUDIES = {"F0": (60, cer_formal.EARLY), "F1": (90, cer_formal.LATE)}


def configure(path, **overrides):
    cfg = _read(path)
    keys = {"dataset", "split", "init_cls", "increment", "seed", "fixed_epochs", *PATHS}
    if "study" in cfg:
        if not isinstance(cfg["study"], str) or cfg["study"] not in STUDIES:
            raise ValueError("unknown development study")
        keys.update(("study", "fixed_milestones"))
    elif "fixed_milestones" in cfg:
        keys.add("fixed_milestones")
    if set(cfg) not in (keys | {"order_seed"}, keys | {"class_order"}):
        raise ValueError("invalid CER config fields or ambiguous class order")
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    if cfg["dataset"] != "cifar100" or cfg["split"] not in ("official", "dev"):
        raise ValueError("expected CIFAR100 official or dev")
    for name in ("seed", "order_seed"):
        if name in cfg and (type(cfg[name]) is not int or not 0 <= cfg[name] < 2**32):
            raise ValueError(f"invalid {name}")
    schedule(cfg)
    if "fixed_milestones" not in cfg:
        cfg["fixed_milestones"] = list(cer_formal.milestones(cfg["fixed_epochs"]))
    _study_config(cfg)
    if "study" not in cfg and _registered_inputs(cfg):
        for name, (epochs, drops) in STUDIES.items():
            if cfg["fixed_epochs"] == epochs and cfg["fixed_milestones"] == list(drops):
                cfg["study"] = name
    for name in PATHS:
        if not isinstance(cfg[name], str) or not cfg[name]:
            raise ValueError(f"missing {name}")
        cfg[name] = str((BASE / cfg[name]).resolve())
    return cfg


def protocol(cfg, tasks, detailed):
    runtime = dev.runtime("formal", "cuda:0", 1)
    runtime["precision"] = "native CLIP -> fp32 -> normalized fp64; fp64 fit and evaluation"
    files = ["main_cer.py", "models/cer_formal.py", "models/cer_joint_train.py",
             "models/cer_proxy_torch_train.py", "models/cer_e0.py",
             "utils/cer_formal_stream.py", "utils/cer_formal_eval.py", "utils/cer_stream.py",
             "utils/cer_proxy_stream.py", "utils/cer_proxy_torch_candidates.py",
             "utils/cer_proxy_candidates.py", "utils/cer_proxy_torch_eval.py", "utils/cer_metrics.py",
             "utils/cer_proxy_device.py", "utils/cer_proxy_io.py", "utils/cer_config.py",
             "utils/cer_four_io.py", "utils/cer_snapshot.py", "utils/cer_resources.py"]
    files += ["utils/cer_formal_" + name + ".py" for name in
              ("diagnostics", "probes", "study", "interventions", "competition")]
    _study_config(cfg)
    return dict(version=3, model="CER-P1", config=cfg, tasks=[list(part) for part in tasks],
                runtime=runtime, diagnostics=detailed, checkpoint=digest(Path(cfg["checkpoint"])),
                python=platform.python_version(), numpy=np.__version__,
                code={f: digest(BASE/f) for f in files},
                training=dict(epochs=[30, cfg["fixed_epochs"]], batch=BATCH,
                              fixed_milestones=cfg["fixed_milestones"],
                              local_fork=cfg.get("study") == "F0",
                              lr=LR, old_lr=LR*.1, l1=L1, l2=L2, concepts_per_class=10,
                              optimizer="Adam + coordinate L1 prox", dev_partition_seed=1993))


def _store(folder, state):
    save(folder/"book.json", {k: state[k] for k in ("classes", "names", "records")})
    np.savez(folder/"memory.npz", means=dev.host(state["means"]), text=dev.host(state["text"]))
    (folder/"models").mkdir()
    np.savez(folder/"models"/"final.npz", **{k: dev.host(v) for k, v in state["model"].items()})


def _previous(folder, device):
    # No access to evaluation paths, individual old features or richer audit views.
    book = read(folder/"book.json")
    if set(book) != {"classes", "names", "records"}:
        raise ValueError("unexpected training metadata")
    memory = io.arrays(folder/"memory.npz", ("means", "text"))
    return dict(book, **{k: dev.tensor(v, device) for k, v in memory.items()},
                model=dev.load_model(folder, "final", device))


def _local(p, t):
    return p["config"].get("study") == "F0" and t == len(p["tasks"])-1


def _registered_inputs(cfg):
    return (cfg["split"] == "dev" and (cfg["init_cls"], cfg["increment"]) == (50, 5)
            and cfg["seed"] == cfg.get("order_seed") == 1993 and "class_order" not in cfg)


def _study_config(cfg):
    if "fixed_milestones" in cfg and not isinstance(cfg["fixed_milestones"], list):
        raise ValueError("fixed_milestones must be a list")
    drops = cer_formal.milestones(cfg["fixed_epochs"], cfg.get("fixed_milestones"))
    study = cfg.get("study")
    if study is None:
        return
    if not isinstance(study, str) or cfg["split"] != "dev" or STUDIES.get(study) != (cfg["fixed_epochs"], drops):
        raise ValueError("F0/F1 require their registered development schedules")
    if cfg["dataset"] == "cifar100" and not _registered_inputs(cfg):
        raise ValueError("F0/F1 require B50-I5 and training and order seeds 1993")


def _fingerprint(ids):
    return io.fingerprint(np.asarray(ids, dtype=np.int64))


def _pairing(p, stages):
    # Exclude the treatment (length, milestones and fork), output paths and GPU placement.
    cfg = p["config"]
    shared = {key: p[key] for key in ("model", "tasks", "version", "checkpoint", "code",
                                      "python", "numpy") if key in p}
    if "training" in p:
        shared["training"] = {k: v for k, v in p["training"].items()
                              if k not in ("epochs", "fixed_milestones", "local_fork")}
    return dict(**shared, dataset=cfg["dataset"], split=cfg["split"], seed=cfg["seed"],
                runtime=dev.common_protocol(p)["runtime"], stages=stages,
                initial_epochs=30, batch=BATCH, lr=LR, l1=L1, l2=L2)


def _stage_identity(training, report, pred):
    return dict(training["identity"], inputs=training["inputs"], seed=training["seed"],
                eval_ids=_fingerprint(pred["sample_id"]), eval_labels=_fingerprint(pred["true_class"]),
                eval_release=report["eval_release"])


def _pairing_hash(identity):
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _train(folder, parent, p, tasks, t, source, emit):
    device = p["runtime"]["device"]
    previous = _previous(folder.parent/f"T{t-1}", device) if t else None
    rows = []
    audit = {} if p["diagnostics"] else None
    local = {} if _local(p, t) else None
    is_dev = p["config"]["split"] == "dev"
    classes = sum(tasks, [])
    h = len(classes)-len(tasks[-1])

    def log(row):
        emit(f"Task {t} Epoch {row['epoch']:02}/{30+p['config']['fixed_epochs']} loss={row['objective']:.6f} "
             f"CE={row['classification']:.6f} align={row['semantic']:.6f} "
             f"penalty={row['penalty']:.6f} lr(W,new,old)={row['lr']:.2g},"
             f"{row['lr_new']:.2g},{row['lr_old']:.2g} train={row['train_accuracy']:.3f}% "
             f"concepts={row['effective']}/{row['concepts']} connections={row['active']}")
        rows.append(row)

    with dev.Meter(device) as meter:
        arrival = source.arrive(t)
        ids, x, y = arrival[:3]
        if p["config"]["dataset"] == "cifar100" and not np.array_equal(ids, source.training_ids(t)):
            raise ValueError("training IDs or order differ from the released partition")
        with dev.region("p1_fit"):
            state = cer_formal.learn(arrival, classes, tasks[-1], t,
                                     p["config"]["seed"], previous, log,
                                     fixed_epochs=p["config"]["fixed_epochs"],
                                     fixed_milestones=p["config"].get("fixed_milestones"),
                                     audit=audit, local=local, capture=is_dev)
        model = state["model"]
        identity = dict(train_ids=_fingerprint(ids), active=_fingerprint(model["active"]),
                        classes=_fingerprint(classes), means=dev.fingerprint(state["means"]),
                        train_release=dev.fingerprint(x, y),
                        records=sha256(json.dumps(state["records"], sort_keys=True).encode()).hexdigest(),
                        vocabulary=dev.fingerprint(state["text"]))
        if audit is not None and is_dev:
            counts = competition.training_counts(model["U"], model["W"], x, y, classes, h)
            if sum(row[h+i] for i, row in enumerate(counts["counts"])) != rows[-1]["correct"]:
                raise ArithmeticError("confusion diagonal differs from current accuracy")
    resources = meter.report()
    with io.publish(folder) as out:
        _store(out, state)
        study.store(out, state, h, audit, local)
        if audit is not None and is_dev:
            save(out/"birth_counts.json", counts)
        save(out/"training.json", dict(task=t, epochs=rows, resources=resources, identity=identity,
                                       inputs=source.provenance(t), seed=p["config"]["seed"]+100*t))
        io.commit_unit(out, parent, folder.name)
    if local is not None:
        emit(f"Task {t} local E60=final E90 L60 L90 locked, main trajectory unchanged")
    emit(f"Task {t} training + encoding {resources['wall_s']:.2f}s, model locked")


def _test(folder, model_dir, link, p, tasks, source):
    # The evaluator is the only consumer of the probe heads and local comparisons.
    model = dev.load_model(model_dir, "final", p["runtime"]["device"])
    book = read(model_dir/"book.json")
    classes, t = sum(tasks, []), len(tasks)-1
    h = len(classes)-len(tasks[-1])
    if book["classes"] != classes:
        raise ValueError("wrong class prefix")
    with io.publish(folder) as out:
        with dev.Meter(p["runtime"]["device"]) as meter:
            ids, x, y = source.evaluate_seen(t)
            if p["config"]["dataset"] == "cifar100" and p["config"]["split"] == "dev":
                source.verify_dev_ids(t, ids)
            report, pred = evaluation.evaluate(
                model["U"], model["W"], x, y, ids, classes, h,
                tasks=tasks, active=model["active"], records=book["records"], diagnostics=p["diagnostics"],
                inherited=10*h)
            report["eval_release"] = dev.fingerprint(x, y)
            if p["config"]["split"] == "dev" and p["diagnostics"] and h:
                report["sampling"] = study.interventions(out, model_dir, model, x, y, classes, h)
            if _local(p, t):
                report["local"] = study.local_results(
                    out, model_dir, model, report, pred, ids, x, y, tasks, book["records"], p["diagnostics"])
        save(out/"metrics.json", dict(report, resources=meter.report()))
        np.savez_compressed(out/"predictions.npz", **pred)
        io.commit_unit(out, link, folder.name)


def _csv(path, rows, fields=None):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=fields if fields is not None else list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _finish(root, reports, summary, links, p, tracks, identity):
    dest = root/"summary"
    if dest.exists():
        io.verify_unit(dest, links, "summary")
        return
    rows = evaluation.per_task(reports, summary)
    for t, row in enumerate(rows):
        row["train_seconds"] = read(root/"train"/f"T{t}"/"training.json")["resources"]["wall_s"]
        row["eval_seconds"] = reports[t]["resources"]["wall_s"]
    with io.publish(dest) as out:
        save(out/"results.json", dict(summary, config=p["config"], model=p["model"]))
        save(out/"identity.json", identity)
        _csv(out/"birth_no.csv", tracks, competition.TRACK_FIELDS)
        if "local" in summary:
            _csv(out/"local.csv", [dict(endpoint=name, **row)
                                   for name, row in summary["local"]["endpoints"].items()])
        if p["diagnostics"] and p["config"]["split"] == "dev":
            _csv(out/"coverage.csv", [dict(task=t, **r["sampling"])
                                       for t, r in enumerate(reports) if t])
            groups, final = study.probe_rows(root, len(reports))
            _csv(out/"interventions.csv", groups, study.PROBE_FIELDS)
            _csv(out/"last_closures.csv", final, study.LAST_FIELDS)
            _csv(out/"later.csv", study.later_rows(root, p["tasks"]))
        _csv(out/"tasks.csv", rows)
        _csv(out/"accuracy_matrix.csv", [
            {"task": i, **{f"T{j}": v for j, v in enumerate(line)}}
            for i, line in enumerate(summary["accuracy_matrix"])])
        _csv(out/"summary.csv", [dict(model=p["model"], split=p["config"]["split"],
                                       fixed_epochs=p["config"]["fixed_epochs"],
                                       seed=p["config"]["seed"],
                                       **{k: v for k, v in summary.items() if not isinstance(v, (list, dict))})])
        io.commit_unit(out, links, "summary")


def run(root, p, source, *, resume=False):
    root = Path(root)
    _study_config(p["config"])
    if p["config"]["dataset"] == "cifar100" and p["runtime"]["device"] != "cuda:0":
        raise ValueError("CIFAR runs require CUDA")
    if not resume:
        root.parent.mkdir(parents=True, exist_ok=True)
        with io.publish(root) as out:
            save(out/"protocol.json", p)
            (out/"train").mkdir()
            (out/"eval").mkdir()
    if root.is_symlink() or read(root/"protocol.json") != p:
        raise ValueError("protocol, device, implementation or input changed")
    link = digest(root/"protocol.json")
    reports, predictions, links, identity = [], [], [], []
    count = len(p["tasks"])
    # Reject holes, stale evaluations, and a published summary on an incomplete run.
    lengths = []
    for part in ("train", "eval"):
        found = {f.name for f in (root/part).glob("T*")}
        if len(found) > count or found != {f"T{i}" for i in range(len(found))}:
            raise ValueError("non-contiguous phase prefix")
        lengths.append(len(found))
    if lengths[0]-lengths[1] not in (0, 1) or ((root/"summary").exists() and lengths[1] != count):
        raise ValueError("evaluation cannot precede model lock")
    with (root/"run.log").open("a", encoding="utf8") as log:
        def emit(line):
            print(line, flush=True)
            print(line, file=log, flush=True)

        emit(f"{p['model']} {p['config']['split']} seed={p['config']['seed']} "
             f"epochs=30+{p['config']['fixed_epochs']} output={root}")
        for t in range(count):
            tasks = p["tasks"][:t+1]
            model_dir, test_dir = (root/part/f"T{t}" for part in ("train", "eval"))
            if not model_dir.exists():
                _train(model_dir, link, p, tasks, t, source, emit)
            link = io.verify_unit(model_dir, link, model_dir.name)
            training = read(model_dir/"training.json")
            if (p["config"]["dataset"] == "cifar100" and
                    _fingerprint(source.training_ids(t)) != training["identity"]["train_ids"]):
                raise ValueError("changed training IDs on resume")
            if training["inputs"] != source.provenance(t):
                raise ValueError("changed released vocabulary or encoder")
            if not test_dir.exists():
                _test(test_dir, model_dir, link, p, tasks, source)
            links.append(io.verify_unit(test_dir, link, test_dir.name))
            reports.append(read(test_dir/"metrics.json"))
            with np.load(test_dir/"predictions.npz", allow_pickle=False) as f:
                predictions.append({key: f[key] for key in
                                    ("sample_id", "true_class", "pred_class", "fixed_correct")})
            identity.append(_stage_identity(training, reports[-1], predictions[-1]))
            summary = evaluation.summarize(reports, predictions)
            row = evaluation.per_task(reports, summary)[-1]
            emit(f"Task {t} {p['config']['split']} " + " ".join(
                f"{key}={row[key]:.4f}" if row[key] is not None else f"{key}=NA"
                for key in ("accuracy", "old", "new", "A_avg", "Last", "Forgetting")))
        counts = None
        if p["diagnostics"] and p["config"]["split"] == "dev":
            counts = [read(root/"train"/f"T{t}"/"birth_counts.json") for t in range(count)]
        summary["competition"], tracks = competition.analyze(reports, predictions, counts)
        if summary["competition"]["no_born"] != summary["NO"]:
            raise ArithmeticError("birth NO counts do not reconcile")
        if _local(p, count-1):
            summary["local"] = reports[-1]["local"]
            for name, values in summary["local"]["endpoints"].items():
                emit(f"Local {name} accuracy={values['accuracy']:.4f} Old={values['Old']:.4f} "
                     f"New={values['New']:.4f} NO={values['NO']}")
        identity = _pairing(p, identity)
        summary["pairing_hash"] = _pairing_hash(identity)
        _finish(root, reports, summary, links, p, tracks, identity)
        emit(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (list, dict))}))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--config", type=Path)
    group.add_argument("--resume", type=Path)
    parser.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--fixed-epochs", type=int)
    parser.add_argument("--fixed-milestones", type=int, nargs="*",
                        help="fixed-block epochs after which LR decays (empty for no decay)")
    parser.add_argument("--split", choices=("dev", "official"))
    for flag in ("seed", "order-seed", "init-cls", "increment"):
        parser.add_argument("--"+flag, type=int)
    args = parser.parse_args()
    if args.resume:
        if any(v is not None for k, v in vars(args).items() if k != "resume"):
            parser.error("resume uses the recorded configuration only")
        root = args.resume.resolve(strict=True)
        original = read(root/"protocol.json")
        cfg, detailed = original["config"], original["diagnostics"]
    else:
        cfg = configure(args.config or DEFAULT, seed=args.seed, order_seed=args.order_seed,
                        init_cls=args.init_cls, increment=args.increment, split=args.split,
                        fixed_epochs=args.fixed_epochs, fixed_milestones=args.fixed_milestones)
        detailed = "study" in cfg if args.diagnostics is None else args.diagnostics
        tag = f"{cfg.get('study', cfg['split'])}-s{cfg['seed']}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        root = Path(cfg["output"])/tag
    tasks = schedule(cfg)
    p = protocol(cfg, tasks, detailed)
    torch.manual_seed(cfg["seed"])
    run(root, p, Cifar(cfg, tasks), resume=args.resume is not None)


if __name__ == "__main__":
    main()
