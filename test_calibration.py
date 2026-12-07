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
                    epochs=3, FB_epoch=2, FB_epoch_inc=4, milestones=[], sim=0, sg_num=0,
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
        actual_accuracy = p._compute_accuracy
        snapshots = []
        def controlled_accuracy(model, loader, offset):
            actual = actual_accuracy(model, loader, offset)
            _, x, y = loader.dataset.tensors
            with torch.no_grad():
                scores, _ = model.forward_explainer(x)
                if offset:
                    scores, _ = layer(scores, offset)
            self.assertAlmostEqual(float(actual), float((scores.argmax(1) == y).float().mean() * 100))
            snapshots.append((layer.weights.detach().clone(), {
                k: v.clone() for k, v in model.state_dict().items()
            }))
            return [40, 80, 80, 20][len(snapshots) - 1]
        p._compute_accuracy = controlled_accuracy
        p.building_protos = MagicMock()
        p._compute_relations = MagicMock()
        p._build_feature_set = lambda: setattr(p, "_feature_trainset", dataset(range(p._total_classes), "train", "train"))
        p.cluster = lambda classes, pool: (torch.eye(3), torch.eye(3))
        for task in range(3):
            before = layer.weights.detach().clone()
            snapshots.clear()
            first_weights = []
            def capture(module, inputs):
                if not first_weights:
                    first_weights.append(module.weights.detach().clone())
            hook = layer.register_forward_pre_hook(capture)
            p.incremental_train()
            hook.remove()
            self.assertEqual(len(snapshots), 4 if task else 2)
            if task:
                self.assertTrue(torch.equal(first_weights[0], before))
                self.assertTrue(torch.equal(layer.weights, snapshots[1][0]))
                self.assertFalse(torch.equal(layer.weights, snapshots[2][0]))
                self.assertFalse(torch.equal(layer.weights, snapshots[-1][0]))
                self.assertTrue(any(not torch.equal(v, snapshots[2][1][k])
                                    for k, v in p._network.state_dict().items()))
            else:
                self.assertEqual(first_weights, [])
            for k, v in p._network.state_dict().items():
                self.assertTrue(torch.equal(v, snapshots[1][1][k]))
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

    def test_periodic_accuracy_uses_joint_calibrated_logits(self):
        with patch.dict(sys.modules, {"clip": MagicMock(), "utils.inc_net": MagicMock()}):
            from models.clgcbm import Player
        p = Player.__new__(Player)
        p.stage, p._known_classes, p._device = 1, 2, torch.device("cpu")
        model = nn.Module()
        model.forward_explainer = lambda x: (x, x)
        x = torch.tensor([[1., 0., .9, 0.], [2., 0., 1.9, 0.]])
        loader = DataLoader(TensorDataset(torch.arange(2), x, torch.tensor([2, 2])))
        p.loss_calibration = None
        self.assertEqual(p._compute_accuracy(model, loader, 2).item(), 0)
        p.loss_calibration = LossCalibration()
        with torch.no_grad():
            p.loss_calibration.weights[2] = -1
        self.assertEqual(p._compute_accuracy(model, loader, 2).item(), 100)

    def test_gate_and_task_zero_match_with_switch_off_and_on(self):
        with patch.dict(sys.modules, {"clip": MagicMock(), "utils.inc_net": MagicMock()}):
            from models.clgcbm import Player
        for known in (0, 5):
            results = []
            for enabled in (False, True):
                torch.manual_seed(21)
                p = Player.__new__(Player)
                p.args = dict(lr=.02, epochs=6, print_freq=1, FB_lr_init=.01, FB_epoch=3,
                              sim=0, milestones=[])
                p._device = torch.device("cpu")
                p._known_classes, p._cur_task, p.stage = known, int(bool(known)), 0
                p.loss_calibration = LossCalibration() if enabled else None
                if enabled:
                    p.loss_calibration.forward = MagicMock(side_effect=AssertionError("unexpected calibration"))
                gate = nn.Module()
                gate.gate = nn.Linear(3, 2, bias=False)
                with torch.no_grad():
                    gate.gate.weight.copy_(torch.eye(3)[:2])
                gate.forward = gate.gate.forward
                x, labels = torch.eye(3)[:2], torch.arange(2)
                loader = DataLoader(TensorDataset(x, labels + known), batch_size=2)
                with self.assertLogs(level="INFO") as logs:
                    chosen = p._train(gate, loader, loader)
                self.assertEqual(len(logs.output), 2)
                self.assertIn("epoch:0,", logs.output[0])
                self.assertIn("epoch:1,", logs.output[1])
                self.assertFalse(torch.equal(chosen.weight, gate.gate.weight))
                observed = [chosen.weight.detach(), gate.gate.weight.detach()]
                if not known:
                    p.stage, p._total_classes, p.topk = 1, 2, 2
                    net = TinyNetwork()
                    net.update_explainer(1, 2, False)
                    p._network = net
                    train = DataLoader(TensorDataset(labels, x, labels), batch_size=2)
                    net.explainer, net.unity = p._train(net, train, train)
                    p.test_loader = train
                    p._evaluate = lambda pred, y: torch.as_tensor(pred)
                    predictions, _ = p.eval_task()
                    observed.extend([*net.state_dict().values(), predictions])
                results.append(observed)
            for off, on in zip(*results):
                self.assertTrue(torch.equal(off, on))


if __name__ == "__main__":
    unittest.main()
