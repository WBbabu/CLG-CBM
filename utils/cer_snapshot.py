"""Read only the training portion of a completed P1C trajectory, in time order."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from models.cer_e0 import Head, fit_head
from utils.cer_statistics import Moments, rank_concepts, ridge


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_arrays(path, keys):
    # NPZ members are decompressed lazily. Never materialize the dev arrays.
    with np.load(path, allow_pickle=False) as archive:
        return tuple(archive[key] for key in keys)


def check_support(support, size, width):
    if len(support) != size or any(
            len(row) != 32 or len(set(row)) != 32 or
            any(type(k) is not int or not 0 <= k < width for k in row) for row in support):
        raise ValueError("invalid 32-concept support")


def refit(stats, axes, support, penalties):
    """Equal supports may have different frozen penalties after exchanges."""
    check_support(support, len(stats.classes), len(axes))
    groups = {}
    for i, row in enumerate(support):
        groups.setdefault((row, penalties[i]), []).append(i)
    weight = np.zeros((len(support), len(axes)))
    bias = np.empty(len(support))
    fits = [None] * len(support)
    for (row, penalty), indices in groups.items():
        w, b, info = ridge(stats, axes[list(row)], indices, fixed_penalty=penalty)
        weight[np.ix_(indices, row)] = w
        bias[indices] = b
        for i in indices:
            fits[i] = info
    return Head(stats.classes, support, weight, bias, tuple(fits))


@dataclass(frozen=True)
class Snapshot:
    t: int
    stats: Moments
    old: Moments | None
    text: np.ndarray
    axes: np.ndarray
    base: Head
    penalties: np.ndarray
    births: np.ndarray
    words: tuple
    learned_at: np.ndarray
    used_at: np.ndarray

    @property
    def n_old(self):
        return len(self.old.classes) if self.old is not None else 0


def protocol(root):
    config = read(root / "effective_config.json")
    complete = read(root / "completion.json")
    if (config["mode"] != "trajectory" or config["split"] != "dev"
            or (config["t0_steps"], config["inc_steps"], config["budget"]) != (200, 200, 32)
            or config["checkpoints"] is not None or config["early_stopping"]
            or complete["partial"] or complete["last_task"] != 10
            or config["metadata"]["seed"] != 1993
            or config["metadata"]["model"] != "ViT-B/16"
            or config["configured"]["train_per_class"] != 400
            or config["configured"]["evaluation_per_class"] != 100
            or (config["ridge_relative"], config["mapping_lr"], config["alignment_weight"])
            != (.001, .001, 1.)):
        raise ValueError("expected complete P1C B50-I5 dev 200/200, seed 1993")
    order = np.random.RandomState(1993).permutation(100)
    tasks = [part.tolist() for part in np.split(order, np.arange(50, 100, 5))]
    if config["tasks"] != tasks:
        raise ValueError("class order mismatch")
    return tasks


def load_train_snapshot(root, t, arrivals, previous):
    """Only this stage's files and the previous original snapshot are inputs."""
    if (previous is None and t != 0) or (previous is not None and previous.t + 1 != t):
        raise ValueError("nonsequential P1C input")
    folder = Path(root) / f"T{t}"
    step = folder / "step_200"
    meta = read(folder / "support.json")
    old = previous.stats if previous is not None else None
    classes = (() if old is None else old.classes) + tuple(arrivals)
    n = 0 if old is None else len(old.classes)
    if (len(set(classes)) != len(classes) or tuple(meta["classes"]) != classes
            or meta["inherited_classes"] != n or meta["carry_step"] != 200):
        raise ValueError("invalid class prefix or carry step")
    means, counts, second, text = read_arrays(
        folder / "state.npz", ("means", "counts", "second", "axes"))
    width, d = text.shape
    if (means.shape != (len(classes), d) or counts.shape != (len(classes),)
            or counts.dtype.kind not in "iu"
            or (counts < 2).any() or second.shape != (d, d)
            or not np.isfinite(counts).all() or not np.allclose(second, second.T, atol=1e-12, rtol=0)):
        raise ValueError("invalid moments")
    stats = Moments(classes, counts, means, second)
    births = np.r_[previous.births if previous is not None else np.empty(0, int),
                   np.full(len(arrivals), t, int)]
    words = tuple(read(folder / "concepts.json"))
    if (len(words) != width or len({word["text"].casefold() for word in words}) != width
            or any(not word["text"].strip() for word in words)):
        raise ValueError("word bank mismatch")
    first = 0 if previous is None else len(previous.words)
    born = dict(zip(classes, births))
    for k, word in enumerate(words):
        sources = word["sources"]
        if (k != word["id"] or not sources or word["born"] != min(s["task"] for s in sources)
                or any(" ".join(s["raw"].split()).casefold() != word["text"].casefold()
                       for s in sources)
                or not 0 <= word["born"] <= t or (k >= first) != (word["born"] == t)
                or any(born[s["class"]] != s["task"] for s in sources)):
            raise ValueError("invalid concept provenance")
        if k < first and (word["text"] != previous.words[k]["text"]
                          or word["born"] != previous.words[k]["born"]
                          or [s for s in sources if s["task"] < t] != previous.words[k]["sources"]):
            raise ValueError("rewritten word history")
    ids, directions, weight, bias, labels = read_arrays(
        step / "model.npz", ("ids", "directions", "weight", "bias", "classes"))
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids < 0).any()
            or (ids >= width).any() or len(set(ids)) != len(ids)
            or directions.shape != (len(ids), d) or tuple(labels) != classes
            or weight.shape != (len(classes), width) or bias.shape != (len(classes),)):
        raise ValueError("invalid model axes or class order")
    for array in (means, second, text, directions, weight, bias):
        if array.dtype != np.float64 or not np.isfinite(array).all():
            raise ValueError("expected finite FP64 snapshot")
    axes = text.copy()
    axes[ids] = directions
    for array in (text, axes):
        np.testing.assert_allclose(np.linalg.norm(array, axis=1), 1., atol=1e-10, rtol=0)
    support = tuple(tuple(row) for row in meta["support"])
    check_support(support, len(classes), width)
    if previous is not None:
        for before, now in ((previous.text, text), (previous.axes, axes),
                            (old.means, means), (old.counts, counts)):
            np.testing.assert_array_equal(before, now[:len(before)])
        if previous.base.support != support[:n]:
            raise ValueError("rewritten reference support")
    ranks = rank_concepts(stats, text, arrivals)
    if any(tuple(ranks[c][0][:32]) != row for c, row in zip(arrivals, support[n:])):
        raise ValueError("support differs from P1C birth ranking")
    active = sorted({k for row in support[n:] for k in row if k >= first})
    if (active != meta["active"] or meta["actual_updates"] != (200 if active else 0)
            or not set(ids[ids >= first]) <= set(active)):
        raise ValueError("invalid birth learning record")
    learned, used = (np.full(width, -1, int) for _ in range(2))
    if previous is not None:
        learned[:first], used[:first] = previous.learned_at, previous.used_at
    learned[active] = t
    for k in set(np.ravel(support)):
        if used[k] < 0:
            used[k] = t
    # P1C fixes each penalty BEFORE mapping. Do not read mixed diagnostics.json.
    raw = fit_head(stats, text, support)
    penalties = np.array([f["raw_penalty"] for f in raw.fit])
    head = refit(stats, axes, support, penalties)
    for actual, expected in ((head.weight, weight), (head.bias, bias)):
        np.testing.assert_allclose(actual, expected, atol=1e-10, rtol=1e-8)
    permitted = np.zeros_like(weight, dtype=bool)
    np.put_along_axis(permitted, np.asarray(support), True, axis=1)
    if np.any(weight[~permitted] != 0):
        raise ValueError("nonzero coefficient outside support")
    return Snapshot(t, stats, old, text, axes, Head(classes, support, weight, bias, head.fit),
                    penalties, births, words, learned, used)


def snapshots(root):
    tasks = protocol(root)
    previous = None
    for t, arrivals in enumerate(tasks):
        current = load_train_snapshot(root, t, arrivals, previous)
        if current.axes.shape[1] != 512 or not np.all(current.stats.counts == 400):
            raise ValueError("P1C feature dimension or counts mismatch")
        yield current
        previous = current
