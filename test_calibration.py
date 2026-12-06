import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from utils.data_manager import DataManager
from utils.loss_calibration import LossCalibration, configured_calibration, prediction_metrics, within_group_errors


class TinyNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.unity = nn.ModuleList()

    def update_explainer(self, pool, size, bias):
        self.explainer = nn.Linear(3, 3)
        self.unity.append(nn.Linear(3, size, bias=bias))

    def forward_explainer(self, inputs):
        features = self.explainer(inputs)
        return torch.cat([head(features) for head in self.unity], 1), features


class CalibrationTest(unittest.TestCase):
    def test_formula_gradients_and_ranking(self):
        layer = LossCalibration()
        x = torch.tensor([[3., 2., 2.9, 1.], [1., 0., 1.1, 0.]])
        adjusted, delta = layer(x, 2)
        self.assertTrue(torch.equal(adjusted, x))
        self.assertTrue(torch.equal(delta, torch.zeros(2)))
        nn.functional.cross_entropy(adjusted, torch.tensor([2, 2])).backward()
        self.assertTrue(torch.all(layer.weights.grad != 0))
        with torch.no_grad():
            layer.weights.copy_(torch.tensor([-1., 0., 2.]))
        adjusted, delta = layer(x, 2)
        self.assertTrue(torch.allclose(delta, 2 * torch.tanh(2 - x[:, 0])))
        self.assertEqual(adjusted.argmax(1).tolist(), [2, 0])
        for group in (slice(None, 2), slice(2, None)):
            self.assertTrue(torch.equal(x[:, group].argsort(), adjusted[:, group].argsort()))
        self.assertIs(layer(x, 0)[0], x)

    def test_full_data_and_mode_isolation(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(configured_calibration("cpu"))
            os.environ["CLG_LOSS_CALIBRATION"] = "1"
            for key in ("CLG_CALIBRATION_DIR", "CLG_CALIBRATION_MODE"):
                with patch.dict(os.environ, {key: "legacy"}), self.assertRaises(ValueError):
                    configured_calibration("cpu")
            ids = np.arange(50000)
            raw = SimpleNamespace(train_data=ids, train_targets=ids % 100,
                                  test_data=ids[:10000], test_targets=ids[:10000] % 100,
                                  use_path=False, train_trsf=[], test_trsf=[], download_data=lambda: None)
            with patch("utils.data_manager._get_idata", return_value=raw):
                dm = DataManager("cifar100", True, 1993, 50, 5)
                whole = dm.get_dataset(range(100), "train", "train")
                np.testing.assert_array_equal(np.bincount(whole.labels), np.full(100, 500))
                self.assertEqual(len(dm.get_dataset([0], "train", "train", ret_data=True)[0]), 500)

    def test_training_lifecycle_and_formal_evaluation(self):
        with patch.dict(sys.modules, {"clip": MagicMock(), "utils.inc_net": MagicMock()}):
            from models import clgcbm
        torch.manual_seed(9)
        args = dict(dataset="cifar100", shuffle=True, seed=1993, init_cls=5, increment=2,
                    device=[torch.device("cpu")], memory_size=0, pool=1, batch_size=32,
                    num_workers=0, pa_num_prototypes=8, FB_lr_init=.01, FB_lr_inc=.01,
                    epochs=3, FB_epoch=2, FB_epoch_inc=2, milestones=[], sim=0, sg_num=0,
                    lr=.01, print_freq=1)
        def dataset(classes, source, mode):
            labels = torch.as_tensor(classes)
            return TensorDataset(torch.arange(len(labels)), nn.functional.one_hot(labels % 3, 3).float(), labels)
        manager = SimpleNamespace(concept_order=list(range(9)), get_dataset=dataset,
                                  get_task_size=lambda task: 2 if task else 5)
        with patch.dict(os.environ, {"CLG_LOSS_CALIBRATION": "1"}, clear=True), \
                patch.object(clgcbm, "PrototypicalNet", return_value=TinyNetwork()), \
                patch.object(clgcbm, "DataManager", return_value=manager):
            p = clgcbm.Player(args)
        layer = p.loss_calibration
        p._compute_accuracy = MagicMock(side_effect=AssertionError("test checkpoint selection"))
        p.building_protos = MagicMock()
        p._compute_relations = MagicMock()
        p._build_feature_set = lambda: setattr(p, "_feature_trainset", dataset(range(p._total_classes), "train", "train"))
        p.cluster = lambda classes, pool: (torch.eye(3), torch.eye(3))
        for task in range(3):
            before = layer.weights.detach().clone()
            p.incremental_train()
            self.assertIs(p.loss_calibration, layer)
            self.assertEqual(torch.equal(before, layer.weights), task == 0)
            if task:
                self.assertTrue(torch.all(layer.weights.grad != 0))
            trained = layer.weights.detach().clone()
            _, inputs, labels = p.test_loader.dataset.tensors
            with torch.no_grad():
                logits, _ = p._network.forward_explainer(inputs)
                adjusted, _ = layer(logits, p._known_classes)
            with self.assertLogs(level="INFO") as logs:
                cnn, _ = p.eval_task()
            report = json.loads(logs.output[-1].split("evaluation ")[1])
            for key, scores in (("raw", logits), ("adjusted", adjusted)):
                expected = prediction_metrics(scores.topk(5).indices[:, 0].numpy(), labels.numpy(), p._known_classes)
                expected["within_old_rank_errors"], expected["within_new_rank_errors"] = within_group_errors(scores, labels, p._known_classes)
                self.assertEqual(report[key], expected)
            self.assertAlmostEqual(cnn["top1"], round(float((adjusted.topk(5).indices[:, 0] == labels).double().mean() * 100), 2))
            self.assertTrue(torch.equal(trained, layer.weights))
            p.after_task()
        # Exercise the real concept-stage loop with local targets and a fixed epoch count.
        p.stage = 0
        gate = nn.Module()
        gate.gate = nn.Sequential(nn.Linear(3, 2))
        gate.forward = MagicMock(side_effect=gate.gate)
        examples = TensorDataset(torch.eye(3)[:2], torch.arange(2) + p._known_classes)
        chosen = p._train(gate, DataLoader(examples, batch_size=2), None)
        self.assertIs(chosen, gate.gate)
        self.assertEqual(gate.forward.call_count, args["epochs"])
        self.assertTrue(torch.equal(trained, layer.weights))
        p._compute_accuracy.assert_not_called()


if __name__ == "__main__":
    unittest.main()
