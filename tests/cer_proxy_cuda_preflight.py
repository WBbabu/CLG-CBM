"""Server checks only. No fitting, evaluation or persistent feature cache."""
import argparse
import json
import os
import platform
import subprocess
from uuid import UUID

import numpy as np
import torch

from utils import cer_proxy_device as dev
from utils import cer_proxy_io as io


def check_binding(arch, smi_uuid):
    def parse(value):
        return UUID(value.strip().removeprefix("GPU-"))

    if parse(arch["uuid"]) != parse(smi_uuid):
        raise RuntimeError("CUDA device UUID differs from the requested nvidia-smi index")
    return str(parse(smi_uuid))


def probe_linalg(device):
    # Exercise the same shapes, dtypes and solver choices as rewire and P5.
    def check(result, target):
        if result.device != torch.device(device) or result.dtype != torch.float64:
            raise RuntimeError("unexpected placement or precision")
        torch.testing.assert_close(result, target, atol=1e-10, rtol=1e-10)

    with dev.Meter(device) as meter, dev.region("fp64_linalg"):
        x = torch.arange(15, dtype=torch.float64, device=device).reshape(5, 3).sin()
        options = {"driver": "gesvd"} if x.is_cuda else {}
        for matrix in (x, x.T):
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False, **options)
            check((u*s) @ vh, matrix)
            check(torch.linalg.svdvals(matrix, **options), s)
        ordered = torch.argsort(x.new_tensor([3., 1., 3., 1.]), stable=True)
        if ordered.tolist() != [1, 3, 0, 2]:
            raise RuntimeError("unstable sorting")
        block = torch.arange(2*3*32*32, device=device, dtype=x.dtype).cos().reshape(2, 3, 32, 32)
        cov = block @ block.transpose(-1, -2) + torch.eye(32, device=device, dtype=x.dtype)
        L, info = torch.linalg.cholesky_ex(cov)
        if info.any():
            raise RuntimeError("FP64 batched Cholesky failed")
        check(L @ L.transpose(-1, -2), cov)
        rhs = block[..., :9, :].transpose(-1, -2)
        check(L @ torch.linalg.solve_triangular(L, rhs, upper=False), rhs)
    return meter.report()


def inputs(args, device):
    from clip.clip import _MODELS
    from utils.cer_proxy_stream import make_source
    from utils.cer_stream import PREFIX, task_terms

    expected = _MODELS["ViT-B/16"].split("/")[-2]
    if len(expected) != 64 or io.digest(args.checkpoint) != expected:
        raise ValueError("checkpoint differs from installed OpenAI ViT-B/16 manifest")
    source = make_source("long1993", data_root=args.data_root, concept_dir=args.concept_dir,
                         checkpoint=args.checkpoint, device=device, tensors=True)
    split = source.stream.split
    classes = sum(source.tasks, ())
    ids = []
    for c in classes:
        train, held = split.train_ids[c], split.dev_ids[c]
        if len(train) != 400 or len(held) != 100:
            raise ValueError("unexpected CIFAR-100 class counts")
        ids.extend((train, held))
    if len(np.unique(np.concatenate(ids))) != 25000 or len(classes) != 50:
        raise ValueError("overlapping training or holdout IDs")
    # Check vocabulary metadata in this isolated process. Encode only released T0 words.
    terms = task_terms(args.concept_dir, classes)
    if any(not isinstance(w, str) or not w.strip() for _, _, w in terms):
        raise ValueError("invalid vocabulary")
    batch_ids, images, labels = next(source.stream.batches(0, evaluation=False))
    if (not np.array_equal(batch_ids, source.training_ids(0)[:64])
            or not set(labels).issubset(source.tasks[0])):
        raise ValueError("unexpected training batch")
    tokens = source.encoder.tokenize([PREFIX+w for _, _, w in source.stream.terms(0)[:64]])
    visual = source._encode(images, True)
    text = source._encode(tokens, False)
    for x in (visual, text):
        if (x.shape != (64, 512) or x.dtype != torch.float64 or not x.is_cuda or
                not torch.isfinite(x).all() or (x.norm(dim=1)-1.).abs().max() > 1e-12):
            raise RuntimeError("invalid on-device CLIP encoding")
    return dict(checkpoint=expected, classes=len(classes), terms=len(terms),
                fingerprint=dev.fingerprint(batch_ids, visual, text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    io.source_args(parser)
    args = parser.parse_args()
    paths = args.data_root, args.checkpoint, args.concept_dir
    if any(paths) and not all(paths):
        parser.error("provide all three input paths or none")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible or not visible.isascii() or not visible.isdecimal():
        parser.error("select one GPU by numeric index")
    device = "cuda:0"
    runtime = dev.runtime("synthetic", device, 8)
    smi_uuid = subprocess.check_output(["nvidia-smi", "-i", visible, "--query-gpu=uuid",
                                        "--format=csv,noheader"], text=True)
    uid = check_binding(runtime["arch"], smi_uuid)
    print(json.dumps(dict(python=platform.python_version(), runtime=runtime, uuid=uid,
                          compiled_arch=torch.cuda.get_arch_list())), flush=True)
    print(json.dumps(probe_linalg(device)), flush=True)
    if all(paths):
        print("INPUTS", json.dumps(inputs(args, device), sort_keys=True))


if __name__ == "__main__":
    main()
