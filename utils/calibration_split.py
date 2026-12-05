import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
import torch


def cifar_split(root, labels):
    labels = np.asarray(labels)
    if not np.array_equal(np.unique(labels, return_counts=True),
                          np.array([np.arange(100), np.full(100, 500)])):
        raise ValueError("Expected 500 training images per CIFAR-100 class")
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "cifar100-validation-seed1993.npy"
    rng = np.random.default_rng(1993)
    expected = np.sort(np.concatenate([
        rng.choice(np.flatnonzero(labels == c), 50, replace=False) for c in range(100)
    ]))
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            np.save(tmp, expected)
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            pass
        finally:
            os.unlink(tmp.name)
    validation = np.load(path, allow_pickle=False)
    if validation.dtype != expected.dtype or not np.array_equal(validation, expected):
        raise ValueError("Stored validation indices disagree with the seeded split")
    train = np.setdiff1d(np.arange(len(labels)), validation)
    return train, validation, hashlib.sha256(validation.astype("<i8").tobytes()).hexdigest()


def calibration_rows(known, logits, original, targets, ids):
    new_score, new_id = logits[:, known:].max(dim=1)
    new_id += known
    if known:
        old_score, old_id = logits[:, :known].max(dim=1)
    else:
        old_score = torch.full_like(new_score, -torch.inf)
        old_id = torch.full_like(new_id, -1)
    # Preserve the formal top-k winner inside its group, including ties.
    old_id = torch.where(original < known, original, old_id)
    new_id = torch.where(original >= known, original, new_id)
    return dict(ids=ids, labels=targets.cpu().numpy(), original=original.cpu().numpy(),
                old_id=old_id.cpu().numpy(), new_id=new_id.cpu().numpy(),
                old_score=old_score.cpu().numpy(), new_score=new_score.cpu().numpy())
