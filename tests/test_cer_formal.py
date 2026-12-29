"""Synthetic-only coverage of the one-command CER learner and evaluator."""
import contextlib
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import main_cer as runner
from models import cer_formal
from run_cer_proxy import fit_common
from utils import cer_proxy_device as dev
from utils.cer_formal_stream import Cifar, schedule
from utils.cer_proxy_stream import make_source
from utils.cer_snapshot import read


class Fixture:
    def __init__(self, device="cpu"):
        self.data = make_source("synthetic", tensors=True, device=device)
        self.p = dict(tasks=[list(g) for g in self.data.tasks], model="CER-P1", diagnostics=False,
                      config=dict(seed=1993, split="synthetic", dataset="synthetic", fixed_epochs=60),
                      runtime=dev.runtime("synthetic", device, 1))
        self.events = []
        self.changed = False

    def arrive(self, t):
        self.events.append(("train", t))
        return self.data.arrive(t)

    def provenance(self, t):
        return self.data.provenance(t)

    def evaluate_seen(self, t):
        self.events.append(("test", t))
        data = [self.data.audit(j, True) for j in range(t+1)]
        ids, x, y = zip(*data)
        return np.concatenate(ids), torch.cat(x)*(-1 if self.changed else 1), torch.cat(y)


class FormalTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"run"
        self.output = StringIO()
        quiet = contextlib.redirect_stdout(self.output)
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def test_official_order_is_independent_of_training_seed(self):
        base = runner.configure(runner.DEFAULT)
        self.assertEqual(base["split"], "official")
        tasks = schedule(base)
        self.assertEqual(list(map(len, tasks)), [50]+[5]*10)
        self.assertEqual(sum(tasks, ()), tuple(np.random.RandomState(1993).permutation(100)))
        self.assertEqual(tasks, schedule(dict(base, seed=77)))
        self.assertNotEqual(tasks, schedule(dict(base, order_seed=77)))
        other = dict(base, init_cls=31, increment=10, class_order=list(reversed(range(100))))
        del other["order_seed"]
        self.assertEqual(schedule(other)[-1], tuple(reversed(range(9))))
        for wrong in ([0]*100, list(range(50))):
            with self.assertRaises(ValueError):
                schedule(dict(other, class_order=wrong))
        with self.assertRaises(ValueError):
            runner.configure(runner.DEFAULT, init_cls=1)
        with self.assertRaises(ValueError):
            runner.configure(runner.DEFAULT, split="holdout")
        with self.assertRaises(ValueError):
            runner.run(self.root, dict(Fixture().p, config=base), None)

    def test_synthetic_population_and_visible_terms_only(self):
        # No CIFAR access. Fake batches check the exact expectations of the real provider.
        provider = Cifar.__new__(Cifar)
        provider.tasks, provider.index = ((9, 5), (1,), (6,)), {9:0, 5:1, 1:2, 6:3}
        from types import SimpleNamespace
        provider.encoder = SimpleNamespace(device="cpu")
        provider._encode = lambda x, image: x
        provider._terms = lambda t: ([(2, "one", "term")], torch.ones(1, 512))
        def batches(t, evaluation):
            self.assertEqual(t, 1)
            n = 100 if evaluation else (500 if provider.stream.mode == "official" else 400)
            raw = np.repeat([9, 5, 1] if evaluation else [1], n)
            yield np.arange(len(raw)), torch.ones(len(raw), 512), raw
        provider.stream = SimpleNamespace(mode="official", batches=batches)
        self.assertEqual(len(provider.arrive(1)[0]), 500)
        self.assertEqual(len(provider.evaluate_seen(1)[0]), 300)
        provider.stream.mode = "dev"
        self.assertEqual(len(provider.arrive(1)[0]), 400)
        with self.assertRaises(ValueError):
            cer_formal.learn(Fixture().arrive(0), [3, 4], [3, 4], 0, 1993, None, self.fail)

    def test_full_schedule_matches_common_p1_and_does_not_mutate_inputs(self):
        import run_cer_proxy
        from utils import cer_proxy_torch_candidates as vocab
        source = Fixture()
        previous = None
        for t in (0, 1):
            arrival = source.arrive(t)
            ids, x, y, words, axes = arrival
            tasks = source.p["tasks"][:t+1]
            classes = sum(tasks, [])
            rows = []
            known = None if previous is None else previous["model"]
            means = x[:0] if previous is None else previous["means"]
            before = deepcopy(previous["records"]) if previous else None
            state = cer_formal.learn(arrival, classes, tasks[-1], t, 1993, previous, rows.append)
            if previous:
                self.assertEqual(previous["records"], before)
            pool = run_cer_proxy.ConceptPool()
            if t:
                pool.records, pool.axes = previous["records"], previous["text"]
                pool.ids = {r["text"].casefold():r["id"] for r in pool.records}
            vocab.add_words(pool, t, words, axes)
            u, w, active = vocab.extend(pool, vocab.eligible(pool, state["names"]), x, y, means, known)
            a, _, stretch = fit_common(u, w, pool.axes[active], x, y, means, classes, 1993+100*t, t == 1)
            if stretch:
                alt = []
                u90, w90 = cer_formal.fit_stage(u, w, pool.axes[active], x, y, means,
                                                 classes, 1993+100*t, alt.append, 90)
                self.assertEqual(len(alt), 120)
                self.assertTrue(torch.equal(u90, stretch[0]) and torch.equal(w90, stretch[1]))
            for field, ref in zip(("U","W"), a[90][:2]):
                torch.testing.assert_close(state["model"][field], ref, atol=0., rtol=0.)
            np.testing.assert_array_equal(active, state["model"]["active"])
            self.assertEqual(len(rows), 90)
            self.assertEqual(rows[0]["cbl_steps"], 0)
            self.assertGreater(rows[30]["cbl_steps"], 0)
            self.assertEqual(rows[-1]["objective"], a[90][-1]["objective"])
            self.assertAlmostEqual(rows[-1]["lr"], 1e-6)
            self.assertTrue(torch.equal(state["means"][:len(means)], means))
            previous = state

    def check_loop(self, device):
        source = Fixture(device)
        result = runner.run(self.root, source.p, source)
        self.assertEqual(source.events, [(s,t) for t in range(3) for s in ("train","test")])
        self.assertEqual(result["new_n"], 72)
        self.assertEqual(len(result["history"]), 3)
        for name in ("results.json", "tasks.csv", "accuracy_matrix.csv", "summary.csv"):
            self.assertTrue((self.root/"summary"/name).is_file())
        for t, k in enumerate((6, 9, 12)):
            folder = self.root/"train"/f"T{t}"
            with np.load(folder/"memory.npz", allow_pickle=False) as f:
                self.assertEqual(f.files, ["means", "text"])
                self.assertEqual(f["means"].shape, (k,16))
            self.assertEqual(dev.load_model(folder,"final",device)["W"].shape, (k,k*10))
            self.assertEqual(len(read(folder/"training.json")["epochs"]), 90)
        self.assertEqual(self.output.getvalue().count("Epoch "), 270)
        source.events.clear()
        self.assertEqual(runner.run(self.root, source.p, source, resume=True), result)
        self.assertEqual(source.events, [])
        with self.assertRaises(FileExistsError):
            runner.run(self.root, source.p, source)

    def test_one_run_all_outputs_and_idempotent_resume(self):
        self.check_loop("cpu")

    def test_cli_creates_distinct_runs_and_restores_saved_protocol(self):
        raw = read(runner.DEFAULT)
        path = self.root.parent/"config.json"
        path.write_text(json.dumps(dict(raw, output=str(self.root))), encoding="utf8")
        source = Fixture()
        # Exercise argument parsing, unique roots and resume without opening CIFAR or CLIP.
        with patch.object(runner, "Cifar", return_value=source), \
                patch.object(runner, "protocol", return_value=source.p), \
                patch.object(runner, "run") as entry:
            with patch("sys.argv", ["main_cer.py", "--config", str(path), "--split", "dev"]):
                runner.main()
                runner.main()
            first, second = [call.args[0] for call in entry.call_args_list]
            self.assertNotEqual(first, second)
            self.assertEqual(first.parent, self.root)
            first.mkdir(parents=True)
            runner.save(first/"protocol.json", dict(source.p, config=runner.configure(path, split="dev")))
            with patch("sys.argv", ["main_cer.py", "--resume", str(first)]):
                runner.main()
            entry.assert_called_with(first.resolve(), source.p, source, resume=True)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_one_gpu_full_synthetic_run(self):
        self.check_loop("cuda:0")

    def test_resume_after_lock_and_holdout_cannot_change_training(self):
        source = Fixture()
        def interrupt(t):
            self.assertTrue((self.root/"train"/"T0"/"manifest.json").is_file())
            raise InterruptedError
        with patch.object(source, "evaluate_seen", side_effect=interrupt), self.assertRaises(InterruptedError):
            runner.run(self.root, source.p, source)
        self.assertFalse((self.root/"eval"/"T0").exists())
        with self.assertRaises(ValueError):
            runner.run(self.root, dict(source.p, diagnostics=True), source, resume=True)
        a = runner.run(self.root, source.p, source, resume=True)
        self.assertEqual(source.events.count(("train", 0)), 1)
        other = self.root.parent/"adversarial"
        source.changed = True
        b = runner.run(other, source.p, source)
        self.assertNotEqual(a["A_avg"], b["A_avg"])
        for t in range(3):
            x, y = [runner._previous(r/"train"/f"T{t}", "cpu") for r in (self.root, other)]
            for key in ("U", "W"):
                self.assertTrue(torch.equal(x["model"][key], y["model"][key]))
            self.assertTrue(torch.equal(x["means"], y["means"]))
            np.testing.assert_array_equal(x["model"]["active"], y["model"]["active"])
        with (self.root/"train"/"T0"/"memory.npz").open("ab") as f:
            f.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "invalid sealed unit"):
            runner.run(self.root, source.p, source, resume=True)
