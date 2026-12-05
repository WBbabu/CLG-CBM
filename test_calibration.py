import contextlib
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import calibrate_scores as cal
from utils.calibration_split import calibration_rows
from utils.data_manager import DataManager


class CalibrationTest(unittest.TestCase):
    def test_formal_export(self):
        with patch.dict(sys.modules, {"clip": MagicMock(), "utils.inc_net": MagicMock()}):
            from models.clgcbm import Player
        from torch.utils.data import DataLoader, TensorDataset
        ds = TensorDataset(torch.arange(6), torch.eye(6), torch.arange(6))
        ds.original_ids = np.arange(6) + 20
        player = Player.__new__(Player)
        player.args = dict(init_cls=5, increment=1, batch_size=3, seed=1993)
        player.topk, player.pa_num_prototypes = 5, 8
        player._known_classes, player._total_classes, player._cur_task = 5, 6, 1
        player._device = torch.device("cpu")
        player._network = MagicMock()
        player._network.forward_explainer.side_effect = lambda x: (x, None)
        player.test_loader = DataLoader(ds, batch_size=3)
        player.data_manager = SimpleNamespace(calibration_dir=None, concept_order=list(range(6)),
                                              split_hash="fixture", get_dataset=lambda *args: ds)
        player._evaluate = lambda pred, labels: pred
        torch.manual_seed(92)
        expected, _ = player.eval_task()
        np.testing.assert_array_equal(expected, torch.eye(6).topk(5).indices.numpy())
        state = torch.get_rng_state()
        with tempfile.TemporaryDirectory() as root:
            player.data_manager.calibration_dir = root
            torch.manual_seed(92)
            actual, _ = player.eval_task()
            np.testing.assert_array_equal(actual, expected)
            self.assertTrue(torch.equal(torch.get_rng_state(), state))
            self.assertEqual(player._network.forward_explainer.call_count, 6)
            for path in Path(root).rglob("*.npz"):
                with np.load(path) as row:
                    np.testing.assert_array_equal(row["ids"], ds.original_ids)
                    np.testing.assert_array_equal(cal.predict(row, 0), expected[:, 0])

    def test_training_sources(self):
        ids = np.arange(50000)
        raw = SimpleNamespace(train_data=ids, train_targets=ids % 100,
                              test_data=ids[:10000], test_targets=ids[:10000] % 100,
                              use_path=False, train_trsf=[], test_trsf=[], download_data=lambda: None)
        with tempfile.TemporaryDirectory() as root, patch("utils.data_manager._get_idata", return_value=raw):
            with patch.dict(os.environ, CLG_CALIBRATION_DIR=""):
                default = DataManager("cifar100", True, 1993, 50, 5)
                np.testing.assert_array_equal(default._train_data, ids)
            with patch.dict(os.environ, CLG_CALIBRATION_DIR=root):
                for init, step in ((50, 5), (10, 10)):
                    dm = DataManager("cifar100", True, 1993, init, step)
                    train = dm.get_dataset(range(init), "train", "train").images
                    one, _, _ = dm.get_dataset([0], "train", "train", ret_data=True)
                    val = dm.get_dataset(range(100), "validation", "test")
                    self.assertEqual(len(train), init * 450)
                    self.assertEqual(len(one), 450)
                    self.assertFalse(np.intersect1d(train, val.original_ids).size)
                    self.assertFalse(np.intersect1d(one, val.original_ids).size)
                    np.testing.assert_array_equal(val.images, val.original_ids)
                    np.testing.assert_array_equal(np.bincount(val.labels), np.full(100, 50))
                    if init == 50:
                        expected = val.original_ids
                    else:
                        np.testing.assert_array_equal(expected, val.original_ids)

    def test_ties(self):
        logits = torch.tensor([[3., 3., 3., 3.], [4., 0., 3., 3.]])
        original = logits.topk(4).indices[:, 0]
        row = calibration_rows(2, logits, original, torch.tensor([0, 2]), np.arange(2))
        row["known"] = 2
        np.testing.assert_array_equal(cal.predict(row, 0), original.numpy())
        np.testing.assert_array_equal(cal.predict(row, 1), [row["new_id"][0], 0])
        self.assertEqual(cal.predict(row, 2)[1], 2)

    def test_common_interval(self):
        def task(lower, upper):
            base = dict(original=np.array([1, 2]))
            run = dict(known=2, labels=np.array([0, 2]), original=np.array([0, 0]),
                       old_score=np.array([upper, lower]), new_score=np.zeros(2),
                       old_id=np.array([0, 0]), new_id=np.array([2, 2]))
            return base, run
        self.assertTrue(2 < cal.select([task(1, 4), task(2, 5)]) < 4)
        self.assertIsNone(cal.select([task(1, 2), task(3, 4)]))

    def test_phase_isolation(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "10-10"
            for stage, source, count in (("select", "validation", 50), ("evaluate", "test", 100)):
                for k in (1, 8):
                    folder = directory / f"K{k}" / source
                    folder.mkdir(parents=True)
                    for task in range(10):
                        known, total = 10 * task, 10 * (task + 1)
                        y = np.repeat(np.arange(total), count)
                        original = y.copy()
                        if k == 1 and task:
                            original[0] = known
                        np.savez(folder / f"task-{task:02d}.npz", task=task, known=known, total=total,
                                 k=k, source=source, seed=1993, init=10, increment=10, order=np.arange(100),
                                 split="fixture", ids=np.arange(len(y)), labels=y, original=original,
                                 old_id=np.minimum(y, known-1), new_id=np.maximum(y, known),
                                 old_score=(y < known).astype(float), new_score=(y >= known).astype(float))
                with patch.object(sys, "argv", ["calibrate_scores", stage, str(directory)]), contextlib.redirect_stdout(io.StringIO()) as output:
                    cal.main()
                if stage == "select":
                    for k in (1, 8):
                        (directory / f"K{k}" / source).rename(directory / f"K{k}" / "hidden")
                else:
                    self.assertTrue(cal.json.loads(output.getvalue())["test_target_met"])


if __name__ == "__main__":
    unittest.main()
