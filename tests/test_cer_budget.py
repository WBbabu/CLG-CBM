import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from test_cer_e0 import SyntheticEncoder, SyntheticStream
from run_cer_e0 import main, run_stream
from models.cer_e0 import INC
from utils.cer_budget import comparisons, conflict, probe_schedule, run_budget

# Pin the original five-point schedule for the P1B regression checks.
PROBES = (0, 20, 50, 100, 200)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.stream = SyntheticStream()
        cls.enc = SyntheticEncoder(cls.stream)
        cls.local = cls.root/"local"
        with patch("torch.optim.Adam", wraps=torch.optim.Adam) as adam:
            cls.result = run_budget(cls.stream, cls.enc, cls.local, local=True, checkpoints=PROBES,
                                    stop_after_task=2)
            cls.count = adam.call_count
        for name, params in (("legacy", {}), ("long", dict(local=False, inc=200)),
                             ("base", dict(local=False, t0=100, inc=20))):
            stream = SyntheticStream()
            runner = run_stream if name == "legacy" else run_budget
            runner(stream, SyntheticEncoder(stream), cls.root/name, stop_after_task=2, **params)

    def test_legacy_scores(self):
        for t in range(3):
            with np.load(self.local/f"T{t}/step_20/predictions.npz") as a, np.load(
                    self.root/f"legacy/T{t}"/INC/"W0.npz") as b:
                np.testing.assert_array_equal(a["scores"], b["scores"])

    def test_continuous_200(self):
        for path in ("T0/step_20", "T1/step_200"):
            with np.load(self.local/path/"model.npz") as a, np.load(self.root/"long"/path/"model.npz") as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])

    def test_adam(self):
        self.assertEqual(self.count, 3)
        for t in range(3):
            self.assertEqual(len(read(self.local/f"T{t}/steps.json")), 200)

    def test_original_history(self):
        for t in range(3):
            with np.load(self.local/f"T{t}/step_20/model.npz") as a, np.load(
                    self.root/f"legacy/T{t}"/INC/"mapping.npz") as b:
                np.testing.assert_array_equal(a["directions"], b["directions"])

    def test_independent_histories(self):
        for folder, budget in (("long",200), ("local",20)):
            with np.load(self.root/folder/f"T1/step_{budget}/model.npz") as a, np.load(
                    self.root/folder/f"T2/step_{budget}/model.npz") as b:
                np.testing.assert_array_equal(a["directions"], b["directions"][:len(a["ids"])])
        self.assertFalse(np.array_equal(np.load(self.root/"long/T2/step_200/model.npz")["directions"],
                                        np.load(self.local/"T2/step_200/model.npz")["directions"]))

    def test_base_only(self):
        self.assertEqual(read(self.root/"base/summary.json")["inherited_steps"], [100,20,20])
        with np.load(self.local/"T0/step_100/model.npz") as a, np.load(
                self.root/"base/T1/step_20/model.npz") as b:
            np.testing.assert_array_equal(a["directions"], b["directions"][:len(a["ids"])])

    def test_old_rows(self):
        with np.load(self.local/"T1/step_0/model.npz") as a:
            for k in PROBES:
                with np.load(self.local/f"T1/step_{k}/model.npz") as b:
                    for key in ("weight","bias"):
                        np.testing.assert_array_equal(a[key][:30], b[key][:30])

    def test_gradients(self):
        x = torch.tensor([[1.,0.],[0.,1.]])
        r = conflict(x, torch.tensor([[-1.,0.],[0.,1.]]))
        self.assertEqual(r["gradient_cosine"], 0.)
        self.assertEqual(r["conflict_fraction"], .5)
        self.assertIsNone(conflict(x, x*0)["gradient_cosine"])

    def test_objectives(self):
        path = self.local/"T1"
        log = read(path/"steps.json")
        for a,b in zip(log, log[1:]):
            self.assertEqual(a["post"], b["pre"])
        info = read(path/"support.json")
        I = [i for i,s in enumerate(info["support"]) if set(info["active"]).intersection(s)]
        for k in PROBES:
            folder = path/f"step_{k}"
            obj = log[k-1]["post"] if k else log[0]["pre"]
            with np.load(path/"state.npz") as state, np.load(folder/"model.npz") as model:
                E = state["axes"]
                E[model["ids"]] = model["directions"]
                mu = state["means"]
                truth = (model["weight"][I] @ E * mu[I]).sum(1)+model["bias"][I]
                self.assertAlmostEqual(obj["ridge"], (1-truth).sum()/len(mu), places=11)
            sim = np.mean(read(folder/"diagnostics.json")["train_alignment"])
            self.assertAlmostEqual(obj["total"], obj["ridge"]+1-sim, places=12)

    def test_skip(self):
        stream = SyntheticStream()
        original = stream.terms
        first = original(0)[0][2]
        stream.phase = -1
        def terms(t):
            rows = original(t)
            return [(c,"test",first) for c in stream.tasks[t]] if t else rows
        stream.terms = terms
        run_budget(stream,SyntheticEncoder(stream),self.root/"skip",local=True,stop_after_task=1)
        self.assertEqual(read(self.root/"skip/T1/steps.json"), [])
        self.assertTrue(read(self.root/"skip/T1/support.json")["skipped_no_active"])
        self.assertEqual(read(self.root/"skip/T1/trends.json")["20_to_1000"]["updates"], 0)

    def test_official_rejected(self):
        stream = SyntheticStream()
        stream.mode = "official"
        with self.assertRaises(ValueError):
            run_budget(stream,None,self.root/"blocked",local=True)
        self.assertEqual(stream.calls, [])

    def test_shared_features(self):
        self.assertEqual(self.stream.calls, [(t,b) for t in range(3) for b in (False,True)])
        self.assertEqual(len(set(self.enc.train_ids)),160)

    def test_eval_isolation_and_stop(self):
        stream = SyntheticStream()
        encoder = SyntheticEncoder(stream)
        original = encoder.images
        encoder.images = lambda batch: original(batch)*(-1 if batch[1] else 1)
        path = self.root/"stop"
        run_budget(stream,encoder,path,local=True,checkpoints=PROBES,stop_after_task=0)
        self.assertFalse((path/"T1").exists())
        self.assertTrue(read(path/"completion.json")["partial"])
        for f in ("resources","paired","checkpoints","effective_config","summary"):
            self.assertTrue(read(path/(f+".json")))
        self.assertEqual(read(path/"T0/steps.json"),read(self.local/"T0/steps.json"))

    def test_pairs(self):
        pairs = read(self.local/"T1/paired.json")
        self.assertEqual(len(pairs),6)
        reports = read(self.local/"T1/summary.json")
        for pair, data in pairs.items():
            a,b = pair.split("_to_")
            self.assertAlmostEqual(data["all"]["delta_pp"],reports[b]["accuracy"]-reports[a]["accuracy"])
            self.assertEqual(data["new"]["net"]+data["old"]["net"], data["all"]["net"])

    def test_zero_budget(self):
        stream = SyntheticStream()
        root = self.root/"zero"
        run_budget(stream, SyntheticEncoder(stream), root, local=False, t0=0, stop_after_task=0)
        self.assertEqual(read(root/"T0/steps.json"), [])
        self.assertEqual(read(root/"T0/summary.json")["0"]["objective"],
                         read(self.local/"T0/summary.json")["0"]["objective"])

    def test_future_concept(self):
        stream = SyntheticStream()
        stream.terms = lambda t: [(999, "future", "unexpected")]
        with self.assertRaisesRegex(ValueError, "concept sources"):
            run_budget(stream, SyntheticEncoder(stream), self.root/"future", local=True)

    def test_summary(self):
        self.assertEqual(self.result["inherited_steps"],[20]*3)
        self.assertEqual(self.result["summary"],read(self.root/"legacy/summary.json")[INC]["summary"])


class DynamicProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        for name, settings in (
            ("default", dict(local=True)),
            ("custom", dict(local=True, checkpoints=(0, 7, 20, 37, 101, 1000), carry_step=37)),
            ("independent", dict(local=False, t0=37, inc=37)),
            ("long", dict(local=True, checkpoints=(0, 20, 2001), stop_after_task=0)),
        ):
            stream = SyntheticStream()
            settings.setdefault("stop_after_task", 1)
            run_budget(stream, SyntheticEncoder(stream), cls.root/name, **settings)

    def test_default(self):
        folder = self.root/"default"
        cfg = read(folder/"effective_config.json")
        self.assertEqual(cfg["checkpoints"], [0,20,50,100,200,300,500,750,1000])
        self.assertFalse(cfg["early_stopping"])
        self.assertEqual(read(folder/"summary.json")["inherited_steps"], [20,20])
        self.assertEqual(len(read(folder/"T1/steps.json")), 1000)
        self.assertEqual(len(read(folder/"T1/paired.json")), 14)
        self.assertEqual(read(folder/"resources.json")[1]["task_output_bytes"],
                         sum(p.stat().st_size for p in (folder/"T1").rglob("*") if p.is_file()))

    def test_no_cap_or_early_stop(self):
        folder = self.root/"long/T0"
        self.assertEqual(len(read(folder/"steps.json")), 2001)
        self.assertTrue((folder/"step_2001/model.npz").exists())
        self.assertEqual(read(folder/"steps.json")[:1000], read(self.root/"default/T0/steps.json"))

    def test_checkpoint_density_independent(self):
        self.assertEqual(read(self.root/"default/T0/steps.json"), read(self.root/"custom/T0/steps.json"))
        for k in (20,1000):
            name = f"T0/step_{k}/model.npz"
            with np.load(self.root/"default"/name) as a, np.load(self.root/"custom"/name) as b:
                for key in a.files:
                    np.testing.assert_array_equal(a[key], b[key])

    def test_carry_matches_independent(self):
        a, b = self.root/"custom", self.root/"independent"
        self.assertEqual(read(a/"summary.json"), read(b/"summary.json"))
        self.assertEqual(read(a/"summary.json")["inherited_steps"], [37,37])
        for t in (0,1):
            file = f"T{t}/step_37/model.npz"
            with np.load(a/file) as x, np.load(b/file) as y:
                for key in x.files:
                    np.testing.assert_array_equal(x[key], y[key])

    def test_custom_pairs(self):
        cfg = read(self.root/"custom/effective_config.json")
        points = cfg["checkpoints"]
        pairs = read(self.root/"custom/T1/paired.json")
        expected = set(zip(points, points[1:])) | {(0,20),(0,37),(20,101),(20,1000),(37,1000)}
        self.assertEqual(set(pairs), {f"{a}_to_{b}" for a,b in expected})
        self.assertEqual(comparisons((0,20), 0), [(0,20)])
        self.assertEqual(comparisons((100,),100), [])

    def test_interval_boundaries(self):
        folder = self.root/"default"
        intervals = read(folder/"trends.json")[1]
        self.assertEqual(intervals, read(folder/"T1/trends.json"))
        log = read(folder/"T1/steps.json")
        performance = read(folder/"T1/summary.json")
        for name, data in intervals.items():
            a,b = map(int, name.split("_to_"))
            self.assertEqual(data["updates"], b-a)
            x, y = log[a]["pre"]["total"], log[b-1]["post"]["total"]
            self.assertAlmostEqual(data["total_relative_drop"], (x-y)/abs(x))
            self.assertEqual(data["grad_total_l2"]["first"], log[a]["grad_total_l2"])
            self.assertEqual(data["grad_total_l2"]["last"], log[b-1]["grad_total_l2"])
            self.assertAlmostEqual(data["mean_step_deg"]["mean"],
                                   np.mean([row["mean_step_deg"] for row in log[a:b]]))
            for group in ("new","old"):
                self.assertEqual(data[group+"_delta_pp"], performance[str(b)][group]["accuracy"]
                                 - performance[str(a)][group]["accuracy"])

    def test_invalid_probes(self):
        for points in ((), (0,), (20,), (0,20,20), (0,20,1), (-1,0,20), (0,1.5,20)):
            with self.assertRaises(ValueError):
                probe_schedule(points)
        with self.assertRaises(ValueError):
            probe_schedule((0,20), 50)
        with self.assertRaises(ValueError):
            run_budget(SyntheticStream(), None, self.root/"bad", local=False, carry_step=0)
        self.assertFalse((self.root/"bad").exists())

    def test_cli(self):
        args = ["run_cer_e0.py", "--output", str(self.root/"cli"), "--device", "cpu",
                "--data-root", "unused", "--checkpoint", "unused", "--convergence",
                "--probe-steps", "0", "20", "50", "2500", "--carry-step", "50"]
        with patch("sys.argv", args), patch("run_cer_e0.run_seed") as runner:
            main()
        parsed = runner.call_args.args[0]
        self.assertEqual(parsed.probe_steps, (0,20,50,2500))
        self.assertEqual(parsed.carry_step, 50)
