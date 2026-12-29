"""T0-only proxy study. Learning receives just the current birth batch."""
from dataclasses import dataclass

import numpy as np

from utils.cer_statistics import unit_rows


REAL_PLANS = ("long1993", "long1994", "long1995", "short1993")
SYNTHETIC_PLANS = ("synthetic", "synthetic-long", "synthetic-short")


def split_t0(plan):
    """Keep the original T0 set fixed even when the within-T0 order changes."""
    if plan not in REAL_PLANS + SYNTHETIC_PLANS:
        raise ValueError(f"unknown proxy plan: {plan}")
    if plan == "synthetic":
        order = np.random.RandomState(1993).permutation(12)
        cuts = [6, 9]
    else:
        order = np.random.RandomState(1993).permutation(100)[:50]
        if plan in ("long1994", "long1995"):
            order = np.random.RandomState(int(plan[-4:])).permutation(order)
        cuts = [45] if "short" in plan else [25, 30, 35, 40, 45]
    return tuple(tuple(map(int, chunk)) for chunk in np.split(order, cuts))


@dataclass(frozen=True)
class _BirthSplit:
    """Adapt CifarDevStream.batches without its cumulative evaluation prefix."""
    tasks: tuple
    train_ids: dict
    dev_ids: dict

    def indices(self, t, evaluation):
        if not 0 <= t < len(self.tasks):
            raise IndexError(t)
        partition = self.dev_ids if evaluation else self.train_ids
        return np.concatenate([partition[c] for c in self.tasks[t]])


class _Source:
    def __init__(self, plan):
        self.tasks = split_t0(plan)
        self.index = {cls: i for i, cls in enumerate(sum(self.tasks, ()))}

    def arrive(self, t):
        """Training API. Labels and term owners index the acquired output rows."""
        ids, x, y = self._batch(t, False)
        terms, text = self._terms(t)
        return ids, x, y, terms, text

    def provenance(self, t):
        return {"synthetic": True}

    def audit(self, t, holdout):
        """Only the separate post-seal auditor may call this method."""
        if not isinstance(holdout, bool):
            raise TypeError("explicit holdout flag required")
        return self._batch(t, holdout)


class _CifarSource(_Source):
    def __init__(self, plan, data_root, concept_dir, checkpoint, device):
        super().__init__(plan)
        from utils.cer_stream import CifarDevStream, LocalCLIP

        # The partition seed is 1993+c in all arms, independent of the trajectory.
        stream = CifarDevStream(data_root, concept_dir, batch_size=64, seed=1993,
                                sizes=(50,), split="dev")
        if set(stream.tasks[0]) != set(self.index):
            raise ValueError("T0 class set differs from protocol")
        stream.split = _BirthSplit(self.tasks, stream.split.train_ids, stream.split.dev_ids)
        stream.tasks = self.tasks
        self.stream = stream
        self.encoder = LocalCLIP(checkpoint, device, 64)

    def provenance(self, t):
        """Bind only released vocabulary and encoder environment, never future text."""
        import clip
        import hashlib
        import json
        from pathlib import Path
        import torch
        import torchvision
        from utils.cer_four_io import digest
        terms = json.dumps(self.stream.terms(t), ensure_ascii=False).encode("utf8")
        package = Path(clip.__file__).parent
        return dict(terms=hashlib.sha256(terms).hexdigest(), device=str(self.encoder.device),
                    torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                    clip={f.name: digest(f) for f in sorted(package.iterdir())
                          if f.is_file() and (f.suffix == ".py" or f.name.endswith(".txt.gz"))})

    def training_ids(self, t):
        return self.stream.split.indices(t, False)

    def _batch(self, t, holdout):
        ids, feats, labels = [], [], []
        for index, images, raw in self.stream.batches(t, evaluation=holdout):
            ids.append(index)
            feats.append(self.encoder.images(images))
            labels.extend(self.index[int(c)] for c in raw)
        y = np.asarray(labels, dtype=np.int64)
        wanted = np.repeat([self.index[c] for c in self.tasks[t]], 100 if holdout else 400)
        if not np.array_equal(y, wanted):
            raise ValueError("CIFAR birth labels or counts do not match the schedule")
        return np.concatenate(ids), np.vstack(feats), y

    def _terms(self, t):
        terms = [(self.index[c], name, word) for c, name, word in self.stream.terms(t)]
        return terms, self.encoder.text([word for _, _, word in terms])


class _TensorCifarSource(_CifarSource):
    """Use the original provider and checkpoint, retaining embeddings on the selected GPU."""
    def _encode(self, values, image):
        import torch
        from utils.cer_proxy_device import tensor, region

        encoder = self.encoder
        with torch.no_grad(), region("clip_image" if image else "clip_text"):
            inputs = tensor(values, encoder.device, values.dtype)
            encode = encoder.model.encode_image if image else encoder.model.encode_text
            # Match the frozen encoder's float() output boundary before FP64 normalization.
            output = encode(inputs).float().double()
            return output / output.norm(dim=1, keepdim=True)

    @staticmethod
    def _join(parts):
        import torch
        x = torch.cat(parts)
        if x.ndim != 2 or x.shape[1] != 512 or not torch.isfinite(x).all():
            raise ValueError("invalid CLIP embeddings")
        return x

    def _batch(self, t, holdout):
        import torch
        from utils.cer_proxy_device import tensor
        ids, features, labels = [], [], []
        for indices, images, raw in self.stream.batches(t, evaluation=holdout):
            ids.append(indices)
            features.append(self._encode(images, True))
            labels.extend(self.index[int(c)] for c in raw)
        y = np.asarray(labels, dtype=np.int64)
        if not np.array_equal(y, np.repeat([self.index[c] for c in self.tasks[t]], 100 if holdout else 400)):
            raise ValueError("CIFAR birth labels or counts do not match the schedule")
        return np.concatenate(ids), self._join(features), tensor(y, self.encoder.device, torch.long)

    def _terms(self, t):
        from utils.cer_stream import PREFIX
        terms = [(self.index[c], name, word) for c, name, word in self.stream.terms(t)]
        blocks = []
        for offset in range(0, len(terms), self.encoder.batch_size):
            batch = terms[offset:offset+self.encoder.batch_size]
            tokens = self.encoder.tokenize([PREFIX+word for _,_,word in batch])
            blocks.append(self._encode(tokens, False))
        return terms, self._join(blocks)


class _SyntheticSource(_Source):
    """Three modes per class, shared nuisance directions, no persistent samples."""
    def __init__(self, plan):
        super().__init__(plan)
        self.d, self.n = (16, 48) if plan == "synthetic" else (32, 60)
        modes = np.random.default_rng([2027, self.d]).normal(size=(3, self.d))
        self.modes = unit_rows(modes)

    def _center(self, c):
        group = c % (3 if self.d == 16 else 11)
        common = np.random.default_rng([2027, group, 0]).normal(size=self.d)
        unique = np.random.default_rng([2027, c, 1]).normal(size=self.d)
        return unit_rows([common + .5 * unique])[0]

    def training_ids(self, t):
        return np.concatenate([c*1000 + np.arange(self.n) for c in self.tasks[t]])

    def _batch(self, t, holdout):
        if not 0 <= t < len(self.tasks):
            raise IndexError(t)
        n = 12 if holdout else self.n
        ids, feats, labels = [], [], []
        for c in self.tasks[t]:
            # Per-class random streams keep long/short matched and splits disjoint.
            rng = np.random.default_rng([2027, c, 2, int(holdout)])
            mode = self.modes[rng.permutation(n) % 3]
            noise = rng.normal(scale=.66/np.sqrt(self.d), size=(n, self.d))
            feats.append(self._center(c) + .8 * mode + noise)
            ids.extend(c * 1000 + (self.n if holdout else 0) + np.arange(n))
            labels.extend([self.index[c]] * n)
        return np.asarray(ids), unit_rows(np.vstack(feats)), np.asarray(labels)

    def _terms(self, t):
        terms, vectors = [], []
        for c in self.tasks[t]:
            rng = np.random.default_rng([2027, c, 3])
            terms.extend((self.index[c], f"kind {c}", f"pattern {c * 20 + j}")
                         for j in range(20))
            vectors.append(self._center(c) + rng.normal(size=(20, self.d)) / np.sqrt(self.d))
        return terms, unit_rows(np.vstack(vectors))


class _TensorSynthetic(_SyntheticSource):
    def __init__(self, plan, device):
        super().__init__(plan)
        self.device = device

    def _batch(self, t, holdout):
        import torch
        from utils.cer_proxy_device import tensor
        ids, x, y = super()._batch(t, holdout)
        return ids, tensor(x,self.device), tensor(y,self.device,torch.long)

    def _terms(self, t):
        from utils.cer_proxy_device import tensor
        terms, axes = super()._terms(t)
        return terms, tensor(axes,self.device)


def make_source(plan, *, data_root=None, concept_dir=None, checkpoint=None, device="cpu", tensors=False):
    if plan in SYNTHETIC_PLANS:
        if any(p is not None for p in (data_root, concept_dir, checkpoint)):
            raise ValueError("synthetic plans must not reference real input paths")
        return _TensorSynthetic(plan, device) if tensors else _SyntheticSource(plan)
    if plan not in REAL_PLANS:
        raise ValueError(f"unknown proxy plan: {plan}")
    if not all((data_root, concept_dir, checkpoint)):
        raise ValueError("local train data, concepts and frozen checkpoint required")
    if tensors and str(device) != "cuda:0":
        raise ValueError("real runs require cuda:0")
    factory = _TensorCifarSource if tensors else _CifarSource
    return factory(plan, data_root, concept_dir, checkpoint, device)
