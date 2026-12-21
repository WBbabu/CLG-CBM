"""From repo root (Linux): PYTHONPATH=. python tests/check_gateway.py [--clip]."""
import argparse
import json

import numpy as np
import torch

from utils.data_manager import DataManager


@torch.no_grad()
def check(use_clip):
    with open("exps/50,5_cifar100.json") as file:
        args = json.load(file)
    manager = DataManager.__new__(DataManager)  # Text only, no image download.
    manager.dataset_name = args["dataset"]
    order = np.random.RandomState(args["seed"][0]).permutation(100)
    torch.manual_seed(1)
    if use_clip:
        import clip
        encoder, _ = clip.load(args["model_size"], device="cuda:0")
    print("CLIP" if use_clip else "synthetic", "task n rank_bound rank cond max_abs_residual")
    start = 0
    for task, end in enumerate(range(args["init_cls"], 101, args["increment"])):
        attrs, _, _ = manager.get_attributes(manager.dataset_name, order[start:end])
        start = end
        if use_clip:
            batch = args["batch_size"]
            prompts = [manager.get_prefix(args) + a for a in attrs]
            x = torch.cat([encoder.encode_text(clip.tokenize(prompts[i:i+batch]).cuda())
                           for i in range(0, len(attrs), batch)]).cpu().float()
        else:
            x = torch.randn(len(attrs), 512)
        x = x / x.norm(dim=-1, keepdim=True)
        cov = torch.cov(x.T)
        d = x.shape[1]
        rank = torch.linalg.matrix_rank(cov).item()
        cond = torch.linalg.cond(cov).item()
        try:
            inverse = torch.linalg.inv(cov)
        except torch.linalg.LinAlgError as error:
            print(task, len(x), min(len(x)-1, d), rank, cond, error)
            continue
        residual = (cov @ inverse - torch.eye(d)).abs().max().item()
        print(task, len(x), min(len(x)-1, d), rank, cond, residual)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", action="store_true")
    check(parser.parse_args().clip)
