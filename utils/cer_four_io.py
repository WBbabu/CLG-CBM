"""Shared, write-once artifacts for frozen CER readouts."""
from hashlib import sha256
import json

import numpy as np

ARMS = ("R00", "R01", "R10", "R11")


def save(path, data):
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, default=encode, allow_nan=False, ensure_ascii=False)


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for buf in iter(lambda: f.read(1024*1024), b""):
            h.update(buf)
        return h.hexdigest()


def prepare_output(path, *inputs):
    path = path.resolve()
    if any(path == root.resolve() or root.resolve() in path.parents for root in inputs):
        raise ValueError("output must be separate from inputs")
    path.mkdir(parents=True, exist_ok=False)
