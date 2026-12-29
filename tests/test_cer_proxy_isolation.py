import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import audit_cer_proxy as audit
import run_cer_proxy as train
from utils import cer_proxy_io as io
from utils.cer_proxy_stream import make_source


class Isolation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        base = Path(temp.name)
        cls.path, cls.report, cls.fork = base / "trace", base / "audit", base / "fork"
        with threadpool_limits(limits=1):
            src = make_source("synthetic")
            train.prepare(cls.path, "synthetic")
            with patch.object(src, "audit", side_effect=AssertionError("P6 leak")):
                train.trace(cls.path, src, stop_after=0)
                if (cls.path / "T1").exists():
                    raise AssertionError("stop-after not respected")
                train.trace(cls.path, src)
                train.score(cls.path)
                train.seal(cls.path)
            train.prepare(cls.fork, "synthetic")
            # Change the richer aggregates before serialization. Preserve all P1 inputs.
            original = train.archive_birth

            def altered(*args):
                views = original(*args)
                for role in ("P3", "P4"):
                    views[role]["correction"] *= -7
                    views[role]["beta"] += 3
                for role in ("D", "P4", "Q"):
                    views[role]["V"] *= 2
                views["D"]["delta"] += .05
                views["REF"]["Astar"] *= .5
                return views

            orig_g3 = train.gmpa.fit_birth

            def diff_seed(x, y, t, seed):
                v = orig_g3(x, y, t, seed)
                v["means"] *= -1
                return v

            with patch.object(train, "archive_birth", altered), patch.object(train.gmpa, "fit_birth", diff_seed):
                train.trace(cls.fork, src)
                train.score(cls.fork)

    def test_higher_information_cannot_move_proposals_carrier_or_low_scores(self):
        for t in range(3):
            stage = f"T{t}"
            for item in ["trace.json", "book.json", "text.npy", "views/P1.npz", "views/P2.npz"]:
                self.assertEqual(io.digest(self.path/stage/item), io.digest(self.fork/stage/item))
            for file in (self.path/stage/"models").iterdir():
                self.assertEqual(io.digest(file), io.digest(self.fork/stage/"models"/file.name))
            if t:
                for role in io.ARMS:
                    item = f"scores-T{t}/{role}.json"
                    same = io.digest(self.path/item) == io.digest(self.fork/item)
                    self.assertEqual(same, role in ("P1", "P2"), role)

    def test_stage_reads_no_future_images_or_terms(self):
        src = make_source("synthetic")
        with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
            root = Path(tmp)/"prefix"
            train.prepare(root, "synthetic")
            original = src.arrive

            def only_current(t):
                if t != 0:
                    raise AssertionError("read the next phase")
                return original(t)

            with patch.object(src, "arrive", only_current), patch.object(
                    src, "audit", side_effect=AssertionError("read holdout")):
                train.trace(root, src, stop_after=0)
                train.trace(root, src, stop_after=0)
                self.assertFalse((root/"T1").exists())
            with patch.object(src, "provenance", return_value=dict(changed=True)):
                with self.assertRaisesRegex(ValueError, "source changed"):
                    train.trace(root, src, stop_after=0)
            with self.assertRaisesRegex(ValueError, "stop-after"):
                train.trace(root, src, stop_after=-1)
            self.assertEqual(io.digest(root/"T0/models/final.npz"),
                             io.digest(self.path/"T0/models/final.npz"))

    def test_no_samples_in_views_and_no_extra_fields(self):
        src = self.path/"T0"
        for arm in (*io.ARMS, "REF"):
            view = io.load_view(src, arm)
            self.assertFalse({"x", "y", "sample_id", "pred", "holdout"} & set(view))
        with TemporaryDirectory() as tmp:
            fake = Path(tmp)
            (fake/"views").mkdir()
            np.savez(fake/"views/P1.npz", **io.load_view(src, "P1"), hidden=np.zeros(1))
            with self.assertRaises(ValueError):
                io.load_view(fake, "P1")
        with self.assertRaises(ValueError):
            io.load_model(src, "../T0")

    def test_lock_is_required_before_audit(self):
        src = make_source("synthetic")
        with patch.object(src, "audit", side_effect=AssertionError("opened before lock")):
            with self.assertRaises(ValueError):
                audit.audit(self.fork, self.report, "truth", src)
        with self.assertRaises(ValueError):
            audit.guard_output(self.path, self.path/"leak")
        with self.assertRaises(FileExistsError):
            train.seal(self.path)

    def test_tamper_and_omission_detected(self):
        for relative in ("l1-scale.json", "T1/trace.json", "T1/views/P1.npz",
                         "T0/models/final.npz", "scores-T2/D.json", "locked.json"):
            item = self.path / relative
            original = item.read_bytes()
            try:
                item.write_bytes(original + b"!" if relative != "locked.json" else b"{}")
                with self.assertRaises(ValueError):
                    io.verify_lock(self.path)
            finally:
                item.write_bytes(original)
        extra = self.path / "T2" / "injected.json"
        try:
            extra.write_text("{}")
            with self.assertRaises(ValueError):
                io.verify_lock(self.path)
        finally:
            extra.unlink()

    def test_original_train_hash_and_disjoint_holdout(self):
        src = make_source("synthetic")
        real = src.audit

        def mismatch(t, holdout):
            ids, x, y = real(t, False)
            return ids, -x, y

        with patch.object(src, "audit", mismatch):
            for split in (True, False):
                with self.assertRaises(ValueError):
                    audit.audit_batches(self.path, src, split)

    def test_interrupted_unit_never_publishes(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/"T0"
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with io.publish(folder) as work:
                    (work / "partial").write_text("unfinished")
                    raise RuntimeError("interrupted")
            self.assertFalse(folder.exists())
            root = Path(tmp)
            with self.assertRaises(ValueError):
                io.publish_lock(root, {"partial": float("nan")})
            self.assertFalse((root/"locked.json").exists())
            io.publish_lock(root, {"complete": True})
            with self.assertRaises(FileExistsError):
                io.publish_lock(root, {"replace": True})
            self.assertEqual(json.loads((root/"locked.json").read_text()), {"complete": True})

    def test_end_to_end_and_restart(self):
        with threadpool_limits(limits=1):
            source = make_source("synthetic")
            for mode in ("truth", "holdout"):
                audit.audit(self.path, self.report, mode, source)
                audit.audit(self.path, self.report, mode, source)
            result = audit.summarize(self.path, self.report)
            original = source.audit
            def changed(t, holdout):
                ids, x, y = original(t, holdout)
                return ids, -x, y
            with patch.object(source, "audit", changed), self.assertRaises(ValueError):
                audit.audit(self.path, self.report, "holdout", source)
        self.assertEqual(result["opportunity"]["guarded"]["pools"], 6)
        self.assertEqual(result["stages"][0]["sets"][0]["matches"]["comparisons"]["all"]["pairs"], 8)
        self.assertEqual(result["overall"]["P1"]["n"], 48)
        self.assertEqual(result["extension"]["sets"], 2)
        self.assertEqual(set(result["by_time"]), {"5", "15", "25", "90"})
        self.assertEqual(set(result["by_age"]), {"1", "2", "remote"})
        self.assertEqual(sum(result["clipping"]["pairs"].values()), 72)
        prior = json.loads((self.report/"holdout-T2/result.json").read_text())
        for record in prior["probes"].values():
            p = record["pair"]
            self.assertEqual(p["birth_error"]["net"]+p["birth_correct"]["net"], p["old"]["net"])
        with np.load(self.report/"holdout-T2/final.npz", allow_pickle=False) as pred:
            self.assertEqual(len(set(pred["sample_id"])), 144)
            self.assertTrue(np.isfinite(pred["ce"]).all())
