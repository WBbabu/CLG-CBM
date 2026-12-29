"""Registered development study. All inputs are synthetic, including CUDA checks."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

import main_cer as runner
from models import cer_formal, cer_proxy_torch_train as core
from tests.test_cer_formal import Fixture
from utils.cer_formal_probes import Probes
from utils.cer_formal_stream import Cifar, schedule
from utils.cer_snapshot import read
from utils.cer_stream import Split


def study_source(name, detailed, device="cpu"):
    source = Fixture(device)
    fixed = 60 if name == "F0" else 90
    source.p["config"].update(study=name, split="dev", fixed_epochs=fixed,
                              fixed_milestones=list(cer_formal.milestones(fixed)))
    source.p["diagnostics"] = detailed
    return source


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        quiet = redirect_stdout(StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_registered_dev_only_same_order_no_full_f2(self):
        paths = [runner.BASE/"exps"/f"cer_f{i}_50,5_cifar100.json" for i in (0, 1)]
        a, b = map(runner.configure, paths)
        self.assertEqual([a["fixed_epochs"], b["fixed_epochs"]], [60, 90])
        self.assertEqual([a["fixed_milestones"], b["fixed_milestones"]], [[30,40,50], [45,60,75]])
        self.assertEqual(schedule(a), schedule(b))
        self.assertEqual(list(map(len, schedule(a))), [50]+[5]*10)
        self.assertNotEqual(a["output"], b["output"])
        self.assertEqual([t for t in range(11) if runner._local(dict(config=a, tasks=schedule(a)), t)], [10])
        self.assertFalse(runner._local(dict(config=b, tasks=schedule(b)), 10))
        with self.assertRaises(ValueError):
            runner.configure(paths[0], split="official")
        with self.assertRaises(ValueError):
            runner.configure(paths[1], fixed_milestones=a["fixed_milestones"])
        with self.assertRaises(ValueError):
            runner.configure(paths[0], init_cls=25)
        with self.assertRaises(ValueError):
            runner.configure(paths[0], fixed_epochs=90)
        for path in paths:
            for change in (dict(seed=42), dict(order_seed=42), dict(fixed_milestones=[])):
                with self.assertRaises(ValueError):
                    runner.configure(path, **change)
        p = Fixture().p
        self.assertNotEqual(runner._pairing(p, []), runner._pairing(dict(p, config=dict(p["config"], seed=5)), []))

    def test_generic_fixed_config_and_cli_are_independent(self):
        for length, name in ((60, "F0"), (90, "F1")):
            cfg = runner.configure(runner.DEFAULT, split="dev", fixed_epochs=length)
            self.assertEqual(cfg["study"], name)
        raw = dict(read(runner.DEFAULT), split="dev", fixed_epochs=90, fixed_milestones=[30, 40, 50])
        path = self.root/"custom.json"
        path.write_text(json.dumps(raw), encoding="utf8")
        self.assertNotIn("study", runner.configure(path))
        self.assertEqual(runner.configure(path, fixed_epochs=100)["fixed_milestones"], [30, 40, 50])
        self.assertNotIn("study", runner.configure(runner.DEFAULT, seed=7, split="dev"))
        with patch.object(runner, "protocol") as protocol, patch.object(runner, "run"), patch.object(runner, "Cifar"):
            for drops in ([2, 5], []):
                argv = ["main_cer.py", "--config", str(path), "--fixed-epochs", "8",
                        "--fixed-milestones", *map(str, drops)]
                with patch("sys.argv", argv):
                    runner.main()
                cfg = protocol.call_args.args[0]
                self.assertEqual((cfg["fixed_epochs"], cfg["fixed_milestones"]), (8, drops))
                self.assertNotIn("study", cfg)

    def test_invalid_fixed_schedules_and_no_custom_four_cell(self):
        for length, drops in ((0, []), (True, []), (60., []), (8, [0]), (8, [1.5]),
                              (8, [1, 1]), (8, [True]), (8, [8]), (8, [5, 2]), (8, "1"),
                              (400, list(range(1, 399)))):
            with self.assertRaises(ValueError):
                runner.configure(runner.DEFAULT, fixed_epochs=length, fixed_milestones=drops)
        with self.assertRaises(ValueError):
            runner.configure(runner.DEFAULT, fixed_epochs=77)
        with self.assertRaisesRegex(ValueError, "local comparison"):
            cer_formal.fit_stage(None, None, None, None, None, [1], [1, 2], 0, self.fail, 60,
                                 fixed_milestones=[2], local={})

    def test_custom_block_lr_and_final_checkpoint_match_reference(self):
        gen = torch.Generator().manual_seed(71)
        def axes(n):
            return torch.nn.functional.normalize(torch.randn(n, 8, generator=gen, dtype=torch.float64))
        u, w, x, means = axes(30), torch.zeros((3, 30), dtype=torch.float64), axes(30), axes(1)*.5
        y = torch.arange(1, 3).repeat_interleave(15)
        first = core.fit_block(u, w, u, 10, x, y, means, 30, 11)[30]
        for length, drops in ((4, []), (91, [1, 49, 90])):
            rates = [core.LR * .1**sum(i >= m for m in drops) for i in range(length)]
            with patch.object(core, "_lr", side_effect=lambda e, n, f: rates[e-1] if e else core.LR):
                ref = core.fit_block(*first[:2], u, 10, x, y, means, length, 12, fixed=True)[length]
            rows = []
            result = cer_formal.fit_stage(u, w, u, x, y, means, list(range(3)), 11, rows.append,
                                          length, fixed_milestones=drops, audit={}, capture=True)
            self.assertEqual([r["lr"] for r in rows[30:]], rates)
            self.assertIn("gradients", rows[-1]["optimization"])
            for actual, expected in zip(result, ref[:2], strict=True):
                self.assertTrue(torch.equal(actual, expected))

    def test_dev_ids_order_and_disjointness(self):
        src = Cifar.__new__(Cifar)
        split = Split(((1,), (0,)), {1:[6], 0:[4]}, {1:[5], 0:[3]})
        src.stream = SimpleNamespace(split=split)
        src.verify_dev_ids(1, [5, 3])
        with self.assertRaises(ValueError):
            src.verify_dev_ids(1, [3, 5])
        split.dev_ids[0][0] = 6
        with self.assertRaises(ValueError):
            src.verify_dev_ids(1, [5, 6])

    def test_snapshot_is_pre_update_and_earliest_maximum(self):
        probes = Probes(2)
        u = torch.eye(21, dtype=torch.float64)
        w = torch.zeros(3, 21, dtype=u.dtype)
        w[0, 20] = 1
        probes.observe(u, w, w*0)
        probes.observe(u, w*2, w*0)
        probes.finish_epoch(1)
        snap = probes.best["closing-1"]
        self.assertEqual(snap["step"], 1)
        self.assertTrue(torch.equal(snap["W"], w))
        self.assertEqual(snap["closing"].tolist(), [[True], [False]])
        probes.observe(u, w*0, w)
        probes.finish_epoch(2)
        self.assertEqual(len(probes.best), 2)

    def test_last_closure_includes_nonpeak_and_excludes_reopened_edges(self):
        probes = Probes(2)
        u = torch.eye(22, dtype=torch.float64)
        w = torch.zeros(3, 22, dtype=u.dtype)
        w[:2,20] = 1.
        probes.observe(u, w, w*0)
        v = w.clone()
        v[1,20] = 0.
        probes.observe(u, w*0, v)
        probes.observe(u, v, w*0)
        probes.finish_epoch(1)
        self.assertEqual(probes.closed_at.tolist(), [[3,0],[1,0]])
        self.assertEqual(probes.finish()["last-3"]["closing"].tolist(), [[True,False],[False,False]])
        probes.observe(u, w*0, v)
        probes.finish_epoch(2)
        self.assertNotIn("last-3", probes.finish())
        self.assertEqual(probes.closed_at.tolist(), [[0,0],[1,0]])

    def test_all_endpoints_match_independent_unbroken_adam_runs(self):
        gen = torch.Generator().manual_seed(7)
        def axes(n):
            return torch.nn.functional.normalize(torch.randn(n, 8, generator=gen, dtype=torch.float64))
        u, w, x, means = axes(40), torch.zeros((4,40), dtype=torch.float64), axes(80), axes(2)*.5
        w[:2, :20] = .01
        y = torch.arange(2,4).repeat_interleave(40)
        first = core.fit_block(u,w,u,20,x,y,means,30,73)[30]
        fixed = (*first[:2],u,20,x,y,means,90,74)
        lr = core._lr
        with patch.object(core, "_lr", side_effect=lambda e, n, f: lr(e, 60, f)):
            early = core.fit_block(*fixed, fixed=True, checkpoints=(60,))
        late = core.fit_block(*fixed, fixed=True, checkpoints=(60,))
        local, audit, rows = {}, {}, []
        main = cer_formal.fit_stage(u,w,u,x,y,means,list(range(4)),73,rows.append,60,
                                    audit=audit, local=local, capture=True)
        self.assertEqual(len(rows), 90)
        self.assertEqual(rows[30]["head_steps"], 2)
        self.assertEqual(local["E90"]["tail"][0]["head_steps"], 122)
        self.assertEqual(local["L90"]["tail"][0]["head_steps"], 122)
        for name, expected in (("E60",early[60]), ("E90",early[90]), ("L60",late[60]), ("L90",late[90])):
            pair = main if name == "E60" else (local[name]["U"],local[name]["W"])
            for actual, ref in zip(pair, expected[:2], strict=True):
                self.assertTrue(torch.equal(actual, ref), name)
            data = audit["life"] if name == "E60" else local[name]["life"]
            np.testing.assert_array_equal(data["final_active"], pair[1][:,20:].numpy() != 0)

    def check_study(self, device):
        hashes = set()
        for name in ("F0", "F1"):
            detailed, plain = self.root/(name+"on"), self.root/(name+"off")
            src = study_source(name, True, device)
            res = runner.run(detailed, src.p, src)
            hashes.add(res["pairing_hash"])
            self.assertEqual("local" in res, name == "F0")
            self.assertEqual(len(res["competition"]["transfer"]), 3)
            self.assertEqual(res["competition"]["no_final"]["n"]+res["competition"]["no_censored"], res["NO"])
            self.assertTrue((detailed/"summary"/"birth_no.csv").exists())
            self.assertTrue((detailed/"summary"/"interventions.csv").exists())
            self.assertTrue((detailed/"summary"/"coverage.csv").exists())
            def rows(name):
                with (detailed/"summary"/name).open(encoding="utf8", newline="") as f:
                    return list(csv.DictReader(f))
            final = rows("last_closures.csv")
            self.assertEqual(len(final), sum(int(row["ended_zero"]) for row in rows("coverage.csv")))
            self.assertEqual(len(final), len({(r["task"],r["class_id"],r["concept_id"]) for r in final}))
            self.assertEqual(len(rows("later.csv")), 3)
            src = study_source(name, False, device)
            baseline = runner.run(plain, src.p, src)
            self.assertEqual(res["pairing_hash"], baseline["pairing_hash"])
            self.assertEqual(res["accuracy_matrix"], baseline["accuracy_matrix"])
            self.assertFalse((plain/"train"/"T1"/"optimization.json").exists())
            if name == "F0":
                self.assertEqual(set(res["local"]["endpoints"]), {"E60","E90","L60","L90"})
                self.assertEqual(res["local"], baseline["local"])
                self.assertEqual(res["local"]["endpoints"]["E60"]["accuracy"], res["Last"])
                self.assertFalse((detailed/"train"/"T1"/"local.json").exists())
            for t in range(3):
                stage = Path("train")/f"T{t}"
                if t:
                    with np.load(detailed/stage/"lifetime.npz") as life:
                        self.assertEqual(life["threshold_mismatch"].sum(), 0)
                        self.assertEqual(len(life["event_m_hat"]), len(life["events"]))
                        opened = life["events"][:, 3] == 1
                        self.assertTrue((np.abs(life["event_m_hat"][opened]) > core.L1).all())
                        np.testing.assert_array_equal(life["opened"]-life["closed"], life["final_active"])
                files = [stage/"models"/"final.npz", stage/"memory.npz", Path("eval")/f"T{t}"/"predictions.npz"]
                if name == "F0" and t == 2:
                    files += [stage/"models"/(key+".npz") for key in ("E90","L60","L90")]
                for path in files:
                    with np.load(plain/path) as a, np.load(detailed/path) as b:
                        for key in a.files:
                            np.testing.assert_array_equal(a[key], b[key], err_msg=f"{path}:{key}")
        self.assertEqual(len(hashes), 1)

    def test_dev_pair_preserves_exact_training_and_predictions(self):
        self.check_study("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_dev_pair_preserves_exact_training_and_predictions(self):
        self.check_study("cuda:0")

    def test_interrupt_at_local_lock_resume_and_tamper(self):
        src = study_source("F0", True)
        root = self.root/"lock"
        original = src.evaluate_seen
        def interrupt(t):
            if t == 2:
                self.assertTrue((root/"train"/"T2"/"manifest.json").exists())
                raise InterruptedError
            return original(t)
        with patch.object(src, "evaluate_seen", side_effect=interrupt), self.assertRaises(InterruptedError):
            runner.run(root, src.p, src)
        src.events.clear()
        res = runner.run(root, src.p, src, resume=True)
        self.assertEqual(src.events, [("test", 2)])
        self.assertEqual(runner.run(root, src.p, src, resume=True), res)
        with (root/"train"/"T2"/"models"/"L60.npz").open("ab") as f:
            f.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "invalid sealed unit"):
            runner.run(root, src.p, src, resume=True)
