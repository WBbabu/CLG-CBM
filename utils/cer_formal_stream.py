"""CIFAR provider. Training and evaluation have disjoint read interfaces."""
from pathlib import Path

import numpy as np
import torch

from utils.cer_config import task_sizes
from utils.cer_proxy_device import tensor
from utils.cer_proxy_stream import _TensorCifarSource
from utils.cer_stream import CifarDevStream, LocalCLIP, Split


def schedule(config):
    sizes = task_sizes(config["init_cls"], config["increment"], 100)
    if sizes[0] < 2 or len(sizes) < 2:
        raise ValueError("need at least two initial classes and an increment")
    if "class_order" in config:
        order = config["class_order"]
        if (not isinstance(order, list) or any(type(c) is not int for c in order)
                or sorted(order) != list(range(100)) or "order_seed" in config):
            raise ValueError("use either a full class_order permutation or order_seed")
    else:
        order = np.random.RandomState(config["order_seed"]).permutation(100)
    return tuple(tuple(map(int, part)) for part in np.split(order, np.cumsum(sizes)[:-1]))


class Cifar:
    """Frozen CLIP. Reuse Stage I encoding and release terms only for the arrival."""
    _encode = _TensorCifarSource._encode
    _join = staticmethod(_TensorCifarSource._join)
    _terms = _TensorCifarSource._terms
    provenance = _TensorCifarSource.provenance

    def __init__(self, config, tasks):
        self.tasks = tasks
        self.index = {c: i for i, c in enumerate(sum(tasks, ()))}
        # The dev partition remains 1993+c regardless of order and optimizer seed.
        self.stream = CifarDevStream(Path(config["data_root"]), config["concept_dir"], 64, 1993,
                                     sizes=tuple(map(len, tasks)), split=config["split"])
        self.stream.split = Split(tasks, self.stream.split.train_ids, self.stream.split.dev_ids)
        self.stream.tasks = tasks
        self.encoder = LocalCLIP(config["checkpoint"], "cuda:0", 64)

    def _features(self, t, evaluation):
        ids, parts, labels = [], [], []
        for idx, images, raw in self.stream.batches(t, evaluation=evaluation):
            ids.append(idx)
            parts.append(self._encode(images, True))
            labels.extend(self.index[int(c)] for c in raw)
        ids = np.concatenate(ids)
        expected = sum(self.tasks[:t+1], ()) if evaluation else self.tasks[t]
        per_class = 100 if evaluation else (500 if self.stream.mode == "official" else 400)
        y = np.asarray(labels, dtype=np.int64)
        if (not np.array_equal(y, np.repeat([self.index[c] for c in expected], per_class))
                or len(np.unique(ids)) != len(y)):
            raise ValueError("incorrect phase, class order or population")
        return ids, self._join(parts), tensor(y, self.encoder.device, torch.long)

    def arrive(self, t):
        return (*self._features(t, False), *self._terms(t))

    def training_ids(self, t):
        return self.stream.split.indices(t, evaluation=False)

    def verify_dev_ids(self, t, ids):
        expected = self.stream.split.indices(t, evaluation=True)
        train = np.concatenate([self.training_ids(i) for i in range(t+1)])
        if not np.array_equal(ids, expected) or np.intersect1d(train, ids).size:
            raise ValueError("wrong development IDs, order or overlap with training")

    def evaluate_seen(self, t):
        return self._features(t, True)
