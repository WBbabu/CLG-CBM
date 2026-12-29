"""Tensor pipeline tests. Use only generated inputs and fresh temporary roots."""
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from threadpoolctl import threadpool_limits

import audit_cer_proxy as audit
import run_cer_proxy as train
from utils import cer_metrics
from utils import cer_proxy_device as dev
from utils import cer_proxy_io as io
from utils import cer_proxy_torch_eval as ev
from utils.cer_four_io import digest, save
from utils.cer_proxy_stream import make_source, _TensorCifarSource, REAL_PLANS
from utils.cer_snapshot import read


class Placement(unittest.TestCase):
    def test_strict_launch(self):
        for name, device, chunk in (("long1993", "cpu", 1), ("synthetic", "cuda:2", 8),
                                    ("synthetic", "cpu", 0)):
            with self.assertRaises(ValueError):
                dev.runtime(name, device, chunk)
        for count in (0, 3):
            with patch.object(torch.cuda, "is_available", return_value=count > 0), \
                    patch.object(torch.cuda, "device_count", return_value=count):
                with self.assertRaises(RuntimeError):
                    dev.runtime("synthetic", "cuda:0", 1)

    def test_four_locks_can_span_devices_but_not_precision(self):
        protocols = {}
        for i, plan in enumerate(REAL_PLANS):
            arch = dict(uuid=str(i%3), visible=str(i%3), capability=[8,9], name="card")
            protocols[plan] = dict(plan=plan, run_name=str(i), tasks=[i], runtime=dict(
                arch=arch, device="cuda:0", precision="FP64", chunk=8))
        root = Path(REAL_PLANS[0])

        def verify(path, *, bind):
            self.assertFalse(bind)
            return protocols[path.name]

        with patch.object(io, "verify_lock", side_effect=verify) as check:
            io.audit_barrier(root, protocols[root.name])
            self.assertEqual(check.call_count, 4)
            protocols["short1993"]["runtime"]["precision"] = "FP32"
            with self.assertRaises(ValueError):
                io.audit_barrier(root, protocols[root.name])
        with patch.object(io, "verify_lock", side_effect=FileNotFoundError):
            with self.assertRaises(FileNotFoundError):
                io.audit_barrier(root, protocols[root.name])
        with self.assertRaises(ValueError):
            audit.guard_output(root, Path(REAL_PLANS[1])/"report")

    def test_resume_precision_chunk_and_reference_mixing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)/"s"
            train.prepare(root, "synthetic", device="cpu")
            p = io.execution(root, "cpu")
            with self.assertRaises(ValueError):
                io.execution(root, "cuda:0")
            for k, v in (("tf32", True), ("chunk", 0), ("engine", "other"), ("precision", "half")):
                q = copy.deepcopy(p)
                q["runtime"][k] = v
                with patch.object(io, "read", return_value=q):
                    with self.assertRaises(ValueError):
                        io.protocol_at(root)
            root = Path(temp)/"oracle"
            train.prepare(root, "synthetic")
            with self.assertRaises(ValueError):
                io.execution(root, None)


class Pipeline(unittest.TestCase):
    device = "cpu"

    def test_frozen_normalization(self):
        source = object.__new__(_TensorCifarSource)
        values = torch.linspace(-2., 2., 3*512).reshape(3,512)
        model = SimpleNamespace(encode_image=lambda x: x.half(), encode_text=lambda x: x.half())
        source.encoder = SimpleNamespace(device=self.device, model=model)
        ref = values.half().float().double()
        ref = ref/ref.norm(dim=1, keepdim=True)
        for image in (True, False):
            got = source._join([source._encode(values, image)])
            self.assertEqual(str(got.device), self.device)
            torch.testing.assert_close(got.cpu(), ref, rtol=1e-12, atol=1e-12)
        with self.assertRaises(ValueError):
            source._join([source._encode(values*0, True)])

    def test_ties_blockers_cohort_and_wrong_to_wrong(self):
        names = [9, 2, 6, 3]
        labels = dev.tensor(names, self.device, torch.long)
        ids = np.arange(6)
        y = dev.tensor([0,0,1,2,3,3], self.device, torch.long)
        rows = np.array([[1,1,1,1],[0,0,1,0],[1,0,2,2],[1,0,0,0],
                         [0,0,0,2],[2,1,0,0]], dtype=float)
        curr = rows.copy()
        curr[3,1] = 2
        curr[1,0] = 4
        ctx = ids, y, labels, names, labels.argsort(), 2, 3
        history = dev.tensor([1,0,1,1,0,1], self.device, torch.bool)
        records, expected = [], []
        for logits in (rows, curr):
            pred, stat = ev._predict(dev.tensor(logits,self.device), ctx)
            ref, info = cer_metrics.predictions(ids, labels[y].cpu().numpy(),
                                                np.asarray(names), logits, 2)
            self.assertEqual(ev._finish(stat)["errors"], info["errors"])
            for k, target in ref.items():
                val = dev.host(pred[k])
                np.testing.assert_array_equal(ev.KINDS[val] if k == "error_type" else val, target)
            records.append(pred)
            expected.append(ref)
        pair, _ = ev._pairs(*records, history, [3])
        pair = ev._finish(pair)
        ev._percentages(pair)
        self.assertEqual(pair, audit.paired(*expected, np.asarray(names), 2, dev.host(history)))
        self.assertEqual(pair["wrong_same_type_change"], 1)

    def test_locked_e2e(self):
        with tempfile.TemporaryDirectory() as temp, threadpool_limits(limits=1):
            root, report = Path(temp)/"s", Path(temp)/"a"
            source = make_source("synthetic", tensors=True, device=self.device)
            train.prepare(root, "synthetic", device=self.device, run_name="test")
            with patch.object(source, "audit", side_effect=AssertionError("training leakage")):
                train.trace(root, source, stop_after=0)
                pin = digest(root/"T0"/"manifest.json")
                with self.assertRaises(ValueError):
                    train.score(root)
                train.trace(root, source)
                self.assertEqual(pin, digest(root/"T0"/"manifest.json"))
                train.score(root)
                with self.assertRaises(ValueError):
                    audit.audit(root, report, "truth", source)
                train.seal(root)
            p = io.verify_lock(root)
            self.assertEqual(p["runtime"]["device"], self.device)
            for name in ("truth", "holdout"):
                audit.audit(root, report, name, source)
                audit.audit(root, report, name, source)
            summary = audit.summarize(root, report)
            self.assertEqual(summary["seal"], digest(root/"locked.json"))
            self.assertEqual(len(summary["stages"]), 2)
            folder = root/"T2"
            # Recompute with the independent NumPy implementation on the very same heads.
            ref = Path(temp)/"ref"
            ref.mkdir()
            raw = make_source("synthetic")
            before = np.load(report/"holdout-T1"/"birth.npy", allow_pickle=False)
            expected, birth = audit.holdout_stage(folder, ref,
                    [raw.audit(t, True) for t in range(3)], before)
            held = report/"holdout-T2"
            np.testing.assert_array_equal(birth, np.load(held/"birth.npy", allow_pickle=False))
            results = read(held/"result.json")
            for point, stat in results["probes"].items():
                other = expected["probes"][point]
                self.assertEqual(stat["pair"], other["pair"])
                self.assertEqual(stat.get("mask"), other.get("mask"))
                for group, values in stat.get("effect", {}).items():
                    for field in ("ce", "true", "margin", "cross_margin", "other_mass"):
                        self.assertAlmostEqual(values[field], other["effect"][group][field], places=10)
                    for path, value in values["path"].items():
                        self.assertAlmostEqual(value, other["effect"][group]["path"][path], places=10)
            if self.device == "cuda:0":
                for stage in (folder, root/"scores-T2", held, report/"truth-T2"):
                    resources = read(stage/"resources.json")
                    self.assertGreater(resources["cuda_peak_allocated_bytes"], 0)
                    self.assertGreater(resources["cuda_stream_s"], 0)
                    self.assertTrue(resources["cuda_intervals_s"])
                    self.assertTrue(all(v > 0 for v in resources["transfer_bytes"].values()))
            save(root/"scores-T1"/"extra.json", {})
            with self.assertRaises(ValueError):
                io.verify_lock(root)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA hardware required")
class CudaPipeline(Pipeline):
    device = "cuda:0"
