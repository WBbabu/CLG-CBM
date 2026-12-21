"""Offline two-task comparison against the pinned Git source. No CLIP download."""
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from trainer import _set_random

BASE = "4704b703247cf6f0106a29fb87b14e615c959a17"
ROOT = Path(__file__).resolve().parents[1]
FLAGS = ("CLG_GMPA", "CLG_STRIDE", "CLG_PSCBM")
DIM = 8


class Encoder(torch.nn.Module):
    logit_scale = torch.tensor(0.)

    def encode_image(self, x):
        return x

    def encode_text(self, x):
        return x


class SyntheticData:
    concept_order = list(range(6))

    def __init__(self, dataset, shuffle, seed, init, increment):
        np.random.seed(seed)
        self.centers = np.random.randn(6, 3, DIM)
        self.attributes = torch.tensor(np.random.randn(60, DIM)).float()

    def get_task_size(self, task):
        return 3

    def get_dataset(self, indices, source, mode, ret_data=False):
        rng = np.random.default_rng(123 if source == 'train' else 456)
        y = np.repeat(indices, [30 + 3 * i for i in indices])
        x = self.centers[y, np.arange(len(y)) % 3] + rng.normal(0, .04, (len(y), DIM))
        data = TensorDataset(torch.arange(len(y)), torch.tensor(x).float(), torch.tensor(y))
        return (x, y, data) if ret_data else data

    def get_attributes(self, dataset, classes):
        attrs = [f"feature {i}" for c in classes for i in range(c * 10, c * 10 + 10)]
        return attrs, classes, list(range(0, len(attrs) + 1, 10))

    def get_prefix(self, args):
        return ""


def load_player(official):
    path = "models/clgcbm.py"
    source = (subprocess.check_output(["git", "show", f"{BASE}:{path}"], cwd=ROOT)
              if official else (ROOT / path).read_bytes())
    module = ModuleType("offline_player")
    clip = ModuleType("clip")
    clip.load = lambda *a, **kw: (Encoder(), None)
    with patch.dict(sys.modules, clip=clip):
        exec(compile(source, path, "exec"), module.__dict__)
    module.DataManager = SyntheticData

    def loader(*args, **kwargs):
        kwargs.update(num_workers=0, pin_memory=False)
        return DataLoader(*args, **kwargs)

    module.DataLoader = loader
    return module


def rng_state():
    state = np.random.get_state()
    return (random.getstate(), state[0], state[1].tobytes(), state[2:],
            torch.get_rng_state().numpy().tobytes())


class PlayerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.base = load_player(True)
        cls.current = load_player(False)

    def run_tasks(self, module, flags, python_seed=1993, combined=False):
        args = json.loads((ROOT / "exps/50,5_cifar100.json").read_text())
        args.update(seed=1993, device=[torch.device("cpu")], pool=2, num_workers=0,
                    epochs=3, FB_epoch=2, FB_epoch_inc=2, print_freq=1, batch_size=24,
                    init_cls=3, increment=3, sg_num=1)
        if combined:
            args["pool"] = 7
        random.seed(python_seed)
        _set_random()
        with patch.dict(os.environ):
            for name in FLAGS:
                os.environ.pop(name, None)
            if flags:
                os.environ.update(zip(FLAGS, flags))
            player = module.Player(args)
        player._network.feat_dim = DIM
        if combined:
            player.data_manager.concept_order = [4, 0, 5, 2, 1, 3]

        def tokenize(texts):
            if not texts[0].split()[-1].isdigit():
                import hashlib
                return torch.tensor([list(hashlib.sha256(t.encode()).digest()[:DIM])
                                     for t in texts]).float() - 128
            rows = player.data_manager.attributes[[int(s.split()[-1]) for s in texts]]
            if texts and texts[0].startswith("a photo without "):
                return rows.roll(1, dims=1)
            return rows

        module.clip.tokenize = tokenize
        player.training_trace = []
        forward = player._network.forward_explainer

        def capture(inputs):
            logits, csv = forward(inputs)
            if torch.is_grad_enabled():
                player.training_trace.append(logits.detach().numpy().tobytes())
            return logits, csv

        player._network.forward_explainer = capture
        samples = []
        original = player._sample_gussian

        def sample(idx, order, n):
            x, y = original(idx, order, n)
            samples.append((idx, tuple(order), y.tolist(), x.numpy().tobytes()))
            return x, y

        player._sample_gussian = sample
        snapshots = []
        for task in range(2):
            with self.assertLogs(level="INFO") as logs, patch("utils.stride.check_sources"):
                player.incremental_train()
            table = player._feature_trainset
            player.topk = min(5, player._total_classes)
            outputs = player._eval_cnn(player.test_loader)
            tensors = [player.bottleneck, *player.ori_protos, *player.ori_covs,
                       *player._network.state_dict().values()]
            self.assertTrue(all(torch.isfinite(t).all() for t in tensors))
            snapshots.append((logs.output, player.raw_concepts.copy(), rng_state(),
                              [t.detach().numpy().tobytes() for t in tensors],
                              [np.asarray(a).tobytes() for a in
                               (table.features, table.labels, *outputs)]))
            player.after_task()
        return snapshots, samples, player

    def test_official_default_and_000(self):
        baseline, samples, _ = self.run_tasks(self.base, None)
        self.assertTrue(samples)
        for idx, order, labels, _ in samples:
            self.assertEqual(labels, [order[2*idx % 3], order[(2*idx+1) % 3]])
        for flags in (None, "000"):
            result, trace, _ = self.run_tasks(self.current, flags)
            self.assertEqual(trace, samples)
            self.assertEqual(result, baseline)

    def test_python_state_changes_supplement_order(self):
        _, a, _ = self.run_tasks(self.base, None)
        _, b, _ = self.run_tasks(self.base, None, python_seed=42)
        self.assertNotEqual(a[0][1], b[0][1])
        self.assertNotEqual(a[0][2], b[0][2])

    def test_invalid_switches(self):
        for flags in ("x00", "020", "00x"):
            with self.assertRaises(ValueError):
                self.run_tasks(self.current, flags)

    def test_all_switches(self):
        runs = {}
        for flags in ("000", "100", "001", "101", "010", "110", "011", "111"):
            with self.subTest(flags=flags):
                run = self.run_tasks(self.current, flags, combined=True)
                states, samples, p = runs[flags] = run
                a, b, c = flags
                width = p._network.explainer.out_features
                print(f"switches={flags} widths={p.cpt_table} "
                      f"fused={p.stride.used if b == '1' else 0} "
                      f"flips={p.stride.flips if b == '1' else 0}")
                self.assertEqual(p.cpt_table[-1], width)
                self.assertEqual(len(p.raw_concepts), width)
                self.assertEqual(p.bottleneck.shape, (width, DIM))
                self.assertEqual([fc.in_features for fc in p._network.unity], [width]*2)
                self.assertEqual(len(states), 2)
                self.assertTrue(samples and p.training_trace)
                self.assertEqual(hasattr(p, "gmpa"), a == "1")
                self.assertEqual(hasattr(p, "stride"), b == "1")
                self.assertEqual(hasattr(p, "owners"), c == "1")
                if c == "1":
                    self.assertLess(width, 42)
                    self.assertEqual(len(p.owners), width)
                    self.assertEqual(len(p.aliases), width)
                    for owners, aliases in zip(p.owners, p.aliases):
                        expected = {p.data_manager.concept_order.index(int(s.split()[-1])//10)
                                    for s in aliases}
                        self.assertEqual(owners, expected)
                else:
                    self.assertEqual(p.cpt_table, [0, 21, 42])
                ref = runs["00" + c][2]
                self.assertEqual(p.raw_concepts, ref.raw_concepts)
                for x, y in zip(p.ori_protos + p.ori_covs, ref.ori_protos + ref.ori_covs):
                    self.assertTrue(torch.equal(x, y))
                if a == "1":
                    self.assertEqual(len(p.gmpa.mixtures), 6)
                    g = runs["10" + c][2].gmpa
                    for cls, mixture in p.gmpa.mixtures.items():
                        for x, y in zip(mixture, g.mixtures[cls]):
                            np.testing.assert_array_equal(x, y)
                if b == "1":
                    base, trace, q = runs[a + "0" + c]
                    self.assertEqual(p.stride.counts, [30, 33, 36, 39, 42, 45])
                    self.assertEqual(p.stride.slopes.shape, (width, 23))
                    self.assertGreater(p.stride.used, 0)
                    self.assertEqual(p.stride.seen, 225)
                    self.assertEqual(len(p.stride.metrics), 8)
                    self.assertEqual(len(p.stride.history["full"]), 2)
                    self.assertEqual(p.stride.metrics["full"]["overall"],
                                     float((np.frombuffer(states[-1][4][-2], dtype=np.int64).reshape(-1, 5)[:,0] ==
                                            np.frombuffer(states[-1][4][-1], dtype=np.int64)).astype(np.float32).mean()))
                    self.assertEqual(p.training_trace, q.training_trace)
                    self.assertEqual(samples, trace)
                    for x, y in zip(states, base):
                        self.assertEqual(x[1:4], y[1:4])
                        self.assertEqual(x[4][:2], y[4][:2])
                        self.assertEqual([s for s in x[0] if "STRIDE" not in s], y[0])

    def test_no_new_concepts_still_adds_classes(self):
        from utils.pscbm import select_concepts

        def empty_second(prefix, bounds, order, offset, features, labels, texts):
            if offset:
                features = np.zeros_like(features)
            return select_concepts(prefix, bounds, order, offset, features, labels, texts)

        with patch("utils.pscbm.select_concepts", side_effect=empty_second):
            _, _, p = self.run_tasks(self.current, "111", combined=True)
        self.assertEqual(p.cpt_table[1], p.cpt_table[2])
        self.assertTrue(torch.equal(p.bottle_dict[0], p.bottle_dict[1]))
        self.assertEqual(p.pool, 0)
        self.assertEqual([fc.out_features for fc in p._network.unity], [3, 3])
        self.assertEqual(p.stride.classes.size(0), 6)

    def test_g3_changes_only_old_rows_before_training(self):
        baseline, samples, ref = self.run_tasks(self.base, None)
        result, trace, player = self.run_tasks(self.current, "100")
        self.assertEqual(result[0][1:], baseline[0][1:])
        self.assertEqual(result[1][1:3], baseline[1][1:3])
        self.assertEqual(samples, trace)
        self.assertEqual(len(player.gmpa.mixtures), 6)
        np.testing.assert_array_equal(player._relations, ref._relations)
        for x, y in zip(player.ori_protos + player.ori_covs, ref.ori_protos + ref.ori_covs):
            self.assertTrue(torch.equal(x, y))
        a, b = player._feature_trainset, ref._feature_trainset
        np.testing.assert_array_equal(a.labels, b.labels)
        labels = np.asarray(a.labels)
        rows = np.asarray(a.features)
        old = labels < 3
        np.testing.assert_array_equal(rows[~old], np.asarray(b.features)[~old])
        self.assertFalse(np.array_equal(rows[old], np.asarray(b.features)[old]))
        for cls, match in enumerate(player._relations):
            expected = player.gmpa.sample(1, cls, int((labels == match).sum()))
            np.testing.assert_array_equal(rows[labels == cls], expected)
