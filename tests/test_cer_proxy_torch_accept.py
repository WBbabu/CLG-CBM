"""Server acceptance must fail closed independently of any physical GPU."""
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import cer_proxy_cuda_accept as accept
from tests import cer_proxy_cuda_preflight as preflight
from utils.cer_four_io import save


class AcceptanceTests(unittest.TestCase):
    def test_device_identity_and_numeric_masks(self):
        uid = "0abcde00-1111-2222-3333-445566778899"
        arch = {"uuid": uid.replace("-", "")}
        self.assertEqual(preflight.check_binding(arch, "GPU-"+uid), uid)
        with self.assertRaises(RuntimeError):
            preflight.check_binding(arch, "GPU-"+uid[:-1]+"0")
        for visible in ("", "GPU-"+uid, "0,1", "0,-1", "0 "):
            with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible):
                with self.assertRaisesRegex(RuntimeError, "numeric"):
                    accept.dev.runtime("synthetic", "cuda:0", 8)

    def test_solver_shapes_and_fp64_on_reference_tensors(self):
        record = preflight.probe_linalg("cpu")
        self.assertIsNone(record["cuda_device"])
        self.assertIsNone(record["cuda_stream_s"])

    def test_missing_or_skipped_cuda_id_is_not_a_success(self):
        ids = accept.REQUIRED_CUDA | {"further_test"}
        result = SimpleNamespace(testsRun=len(ids), passed=ids.copy(), wasSuccessful=lambda: True,
                                 skipped=[], expectedFailures=[])
        accept.check_result(result, ids)
        result.passed.remove(next(iter(accept.REQUIRED_CUDA)))
        with self.assertRaises(RuntimeError):
            accept.check_result(result, ids)
        result.passed = ids
        result.skipped = [("unexecuted", "missing device")]
        with self.assertRaises(RuntimeError):
            accept.check_result(result, ids)

    def test_missing_phase_evidence_is_rejected_even_with_valid_seals(self):
        p = dict(plan="synthetic", runtime=dict(device="cuda:0"), tasks=[0, 1, 2])
        with tempfile.TemporaryDirectory() as tmp, patch.object(accept.io, "verify_lock", return_value=p), \
                patch.object(accept.io, "verify_unit"), patch("sys.stdout", new=io.StringIO()):
            root, audit = Path(tmp)/"s", Path(tmp)/"a"
            root.mkdir()
            save(root/"locked.json", {})
            (audit/"summary").mkdir(parents=True)
            save(audit/"summary"/"summary.json", dict(runtime=p["runtime"], carrier={},
                 seal=accept.digest(root/"locked.json")))
            with self.assertRaises(FileNotFoundError):
                accept.evidence(root, audit)
            calls = []
            with patch.object(accept, "check_resources", side_effect=lambda f, _: calls.append(f)):
                accept.evidence(root, audit)
            self.assertCountEqual(calls, [root/name for name in ("T0","T1","T2","scores-T1","scores-T2")]
                                  + [audit/name for name in ("holdout-T0","holdout-T1","holdout-T2",
                                                             "truth-T1","truth-T2")])

    def test_incomplete_or_invalid_resources(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = dict(cuda_device="cuda:0", cuda_peak_allocated_bytes=1, cuda_peak_reserved_bytes=2,
                        cuda_stream_s=.1, transfer_bytes=dict(h2d=8, d2h=8), cuda_intervals_s=dict(fit=.1))
            save(folder/"resources.json", data)
            with self.assertRaises(KeyError):
                accept.check_resources(folder, ["fit", "missing"])
            folder = folder/"invalid"
            folder.mkdir()
            save(folder/"resources.json", dict(data, cuda_device=None))
            with self.assertRaises(ValueError):
                accept.check_resources(folder, ["fit"])
