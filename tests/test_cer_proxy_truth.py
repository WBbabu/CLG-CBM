import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from run_cer_proxy import score_arm
from utils import cer_proxy_io as io
from utils.cer_four_io import save
from utils.cer_proxy_archive import archive_birth
from utils.cer_proxy_reference import scalar_ce
from utils.cer_proxy_truth import truth_stage


class TrueCohortTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = root = Path(temp.name)
        save(root / "protocol.json", dict(tasks=[[0, 1], [2], [3, 4]], seed=1993))
        save(root / "locked.json", {})  # Entry-point lock verification is tested separately.
        rng = np.random.default_rng(9001)
        folders = [root / f"T{t}" for t in range(3)]
        self.batches = []
        for birth, labels in enumerate(([0, 1], [2])):
            folder = folders[birth]
            n = len(labels)
            y = np.repeat(labels, 32)
            x = rng.normal(size=(len(y), 6))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            batch = np.arange(len(y)) + birth*100, x, y
            self.batches.append(batch)
            views = archive_birth(x, y, rng.normal(size=(max(labels)+1, 7)))
            views["P5"] = dict(labels=np.array(labels), weights=np.full((n, 3), 1/3),
                               means=rng.normal(size=(n, 3, 6)),
                               covariances=np.tile(np.eye(6), (n, 3, 1, 1)),
                               hard=np.full((n, 3), 6), ess=np.full((n, 3), 8.),
                               attempt=np.zeros(n, int), fit_seed=np.arange(n),
                               iterations=np.full(n, 5))
            (folder / "views").mkdir(parents=True)
            save(folder / "trace.json", dict(birth_hash=io.fingerprint(*batch)))
            for name, v in views.items():
                np.savez(folder / "views" / f"{name}.npz", **v)
        self.keep = "e15-h5-keep"
        self.swap = "e15-h5-0-gradient-1"
        (folders[2] / "models").mkdir(parents=True)
        head = rng.normal(size=(5, 6))
        other = head.copy()
        other[-1, 1] += .5
        other[-2, 1] -= .5
        for point, w in [(self.keep, head), (self.swap, other)]:
            np.savez(folders[2] / "models" / f"{point}.npz", U=np.eye(6), W=w, active=np.arange(6))
        save(folders[2] / "trace.json", dict(classes=[0, 1, 2, 3, 4],
             probes=[dict(point=key, epoch=15, budget=5) for key in (self.swap, self.keep)]))
        (root / "scores-T2").mkdir()
        for key in io.ARMS:
            save(root / "scores-T2" / f"{key}.json", score_arm(folders, key))

    def test_population_weights_angles_and_zero_sum_audit(self):
        with threadpool_limits(limits=1):
            audit = truth_stage(self.root, 2, self.batches)
        json.dumps(audit, allow_nan=False)
        self.assertEqual(set(audit), {self.keep, self.swap})
        keep, swap = audit[self.keep], audit[self.swap]
        x, y = (np.concatenate([v[j] for v in self.batches]) for j in (1, 2))
        a = io.affine(io.load_model(self.root / "T2", self.keep))
        self.assertAlmostEqual(keep["value"], scalar_ce(a, x, y)[0], places=13)
        first, second = keep["cohorts"]
        self.assertEqual([first["age"], second["age"]], [2, 1])
        self.assertEqual([first["m"], second["m"]], [3, 2])
        for name in io.ARMS:
            expected = (2*first["arms"][name]+second["arms"][name])/3
            self.assertAlmostEqual(keep["arms"][name], expected, places=13)
            for level in (keep, first, second):
                self.assertLessEqual(abs(level["gradients"][name]["cosine"]), 1.)
        for before, after in zip(keep["cohorts"], swap["cohorts"]):
            path = before["interpolation"]
            self.assertEqual([r["alpha"] for r in path], [0., .25, .5, 1.])
            self.assertAlmostEqual(path[0]["gradient"]["error"], 0., places=13)
            self.assertAlmostEqual(path[-1]["d"], before["d"])
            self.assertAlmostEqual(path[-1]["value"], before["value"])
            self.assertLessEqual(before["lower"], before["value"]+1e-10)
            self.assertGreaterEqual(before["upper"], before["value"]-1e-10)
            contrast = after["direction"]
            self.assertAlmostEqual(contrast["zero_true_gain"], before["value"]-after["value"])
            self.assertAlmostEqual(contrast["zero_p2_gain"], contrast["zero_p3_gain"])
            self.assertAlmostEqual(contrast["correction"], 0.)
            self.assertAlmostEqual(contrast["zero_norm_fraction"], 1.)

    def test_wrong_raw_cohort_and_changed_scores_are_rejected(self):
        with self.assertRaises(ValueError):
            truth_stage(self.root, 2, self.batches[:1])
        with self.assertRaises(ValueError):
            truth_stage(self.root, 2, self.batches[::-1])
        file = self.root / "scores-T2" / "D.json"
        rows = json.loads(file.read_text())
        rows[self.keep][0]["value"] += .01
        file.write_text(json.dumps(rows))
        with self.assertRaises(ArithmeticError):
            truth_stage(self.root, 2, self.batches)
