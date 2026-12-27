"""CER split-isolated CIFAR provider, separate evaluation indices and local CLIP."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from utils.cer_resources import measure
from utils.cer_statistics import unit_rows

from utils.cer_config import DEV, task_sizes
from torchvision.datasets import CIFAR100

TASK_SIZES = task_sizes(DEV["init_cls"], DEV["increment"], 50)
PREFIX = "A bad photo of an object with "


@dataclass(frozen=True)
class Split:
    tasks: tuple
    train_ids: dict
    dev_ids: dict

    def indices(self, t, evaluation):
        if not 0 <= t < len(self.tasks):
            raise IndexError(t)
        classes = sum(self.tasks[:t+1], ()) if evaluation else self.tasks[t]
        index = self.dev_ids if evaluation else self.train_ids
        return np.concatenate([index[c] for c in classes])


def build_dev_split(targets, seed=1993, sizes=TASK_SIZES, n_train=400, n_dev=100, shuffle=True):
    """Provider-private split. Only current task IDs are handed to the learner."""
    y = np.asarray(targets)
    labels = np.unique(y)
    if sum(sizes) > len(labels) or min(*sizes, n_train) <= 0 or n_dev < 0:
        raise ValueError("invalid phase sizes or partition")
    order = (np.random.RandomState(seed).permutation(labels) if shuffle else labels)[:sum(sizes)]
    tasks = tuple(tuple(map(int, part)) for part in np.split(order, np.cumsum(sizes)[:-1]))
    train, dev = {}, {}
    for c in map(int, order):
        idx = np.flatnonzero(y == c)
        if len(idx) != n_train + n_dev:
            raise ValueError(f"unexpected population for class {c}")
        shuffled = np.random.RandomState(seed + c).permutation(idx)
        train[c], dev[c] = shuffled[:n_train].copy(), shuffled[n_train:].copy()
    return Split(tasks, train, dev)


def task_terms(data_dir, classes):
    """The data provider releases only arriving keys. No corpus-wide filtering."""
    path = Path(data_dir)
    with (path / "concepts.json").open(encoding="utf-8") as f:
        terms = json.load(f)
    with (path / "cifar_label2class.json").open(encoding="utf-8") as f:
        names = json.load(f)
    arrivals = []
    for c in classes:
        words = terms[str(c)]
        if not isinstance(words, list) or not words:
            raise ValueError(f"no concept list for class {c}")
        arrivals.extend((c, names[str(c)], word) for word in words)
    return arrivals


class LocalCLIP:
    """An explicit local checkpoint is required. No model alias or download."""
    def __init__(self, checkpoint, device, batch_size):
        path = Path(checkpoint).resolve(strict=True)
        if not path.is_file():
            raise ValueError("expected a local OpenAI ViT-B/16 file")
        import clip
        import torch

        self.device = device
        self.batch_size = batch_size
        self.model, _ = clip.load(str(path), device=device, jit=False)
        self.model.eval().requires_grad_(False)
        visual = self.model.visual
        if (visual.output_dim != 512 or visual.input_resolution != 224 or
                visual.conv1.kernel_size != (16, 16) or visual.conv1.out_channels != 768):
            raise ValueError("P1A requires OpenAI CLIP ViT-B/16")
        self.torch = torch
        self.tokenize = clip.tokenize

    def _encode(self, x, kind, encode):
        with self.torch.inference_mode():
            with measure(kind + "_h2d", gpu=True, transfer_bytes=x.numel() * x.element_size()):
                inputs = x.to(self.device)
            with measure(kind + "_encoder", gpu=True):
                embeddings = encode(inputs).float()
            with measure(kind + "_d2h", gpu=True, transfer_bytes=embeddings.numel() * 4):
                host = embeddings.cpu().numpy()
        return unit_rows(host)

    def images(self, batch):
        return self._encode(batch, "image", self.model.encode_image)

    def text(self, words):
        parts = []
        for i in range(0, len(words), self.batch_size):
            tokens = self.tokenize([PREFIX + s for s in words[i:i+self.batch_size]])
            parts.append(self._encode(tokens, "text", self.model.encode_text))
        return np.concatenate(parts)


class _SingleSplit(CIFAR100):
    """Module-level class for spawn workers. Check only the selected file."""
    def _check_integrity(self):
        from torchvision.datasets.utils import check_integrity
        files = self.train_list if self.train else self.test_list
        return all(check_integrity(str(Path(self.root) / self.base_folder / name), md5)
                   for name, md5 in files)

    def _load_meta(self):
        pass


def _local_train(data_root):
    return _SingleSplit(str(data_root), train=True, download=False)


class CifarDevStream:
    """Only IDs live between phases. Dataset handles are scoped to a batch iterator."""
    def __init__(self, data_root, concept_dir, batch_size, seed, sizes=TASK_SIZES,
                 shuffle=True, split="dev", num_workers=0):
        self.root = data_root
        self.concept_dir = concept_dir
        self.batch_size = batch_size
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        targets = _local_train(data_root).targets
        if len(targets) != 50000 or set(targets) != set(range(100)):
            raise ValueError("expected the original CIFAR100 training split")
        self.mode = split
        self.workers = num_workers
        if split == "dev":
            self.split = build_dev_split(targets, seed, sizes, shuffle=shuffle)
        elif split == "official" and sum(sizes) == 100:
            self.split = build_dev_split(targets, seed, sizes, n_train=500, n_dev=0, shuffle=shuffle)
        else:
            raise ValueError("invalid split or incomplete official protocol")
        self.tasks = self.split.tasks

    def terms(self, t):
        return task_terms(self.concept_dir, self.tasks[t])

    def batches(self, t, evaluation):
        from torch.utils.data import DataLoader, Subset
        from torchvision import transforms

        if evaluation and self.mode == "official":
            data = _SingleSplit(str(self.root), train=False, download=False)
            labels = np.asarray(data.targets)
            if len(labels) != 10000 or not np.all(np.bincount(labels, minlength=100) == 100):
                raise ValueError("expected original CIFAR100 test split")
            ids = np.concatenate([np.flatnonzero(labels == c) for group in self.tasks[:t+1]
                                  for c in group])
        else:
            data = _local_train(self.root)
            ids = self.split.indices(t, evaluation)
        # Same 224x224 bicubic resize and normalization as 4704b703.
        # Its RandomCrop(224) immediately after square resize is the identity.
        data.transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize((0.48145466, 0.4578275, 0.40821073),
                                 (0.26862954, 0.26130258, 0.27577711)),
        ])
        loader = DataLoader(Subset(data, ids.tolist()), batch_size=self.batch_size,
                            shuffle=False, num_workers=self.workers)
        for j, (images, labels) in enumerate(loader):
            start = j * self.batch_size
            yield ids[start:start+len(labels)], images, labels.numpy()
