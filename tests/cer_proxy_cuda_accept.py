"""Strict server acceptance for the synthetic CUDA regression and sealed CLI run."""
import argparse
import math
import os
from pathlib import Path
import unittest

import torch

from utils import cer_proxy_device as dev
from utils import cer_proxy_io as io
from utils.cer_four_io import digest
from utils.cer_snapshot import read


REQUIRED_CUDA = {
    "test_cer_proxy_torch_fit.CUDAFits.test_" + name for name in (
        "analytic_ce_and_alignment_match_autograd",
        "coordinate_threshold_and_optimizer_state",
        "exact_text_fixed_point_and_genuine_small_updates",
        "joint_steps_schedules_and_diagnostic_parity",
        "t0_no_history_full_class_threshold_and_invalid_inputs",
        "proposals_panel_inheritance_and_tie_guard",
        "rank_deficient_rewire_and_rank_quantiles",
        "response_std_across_widths_and_offsets",
        "refit_parameters_and_responses_across_chunks",
        "paired_refits_independent_of_chunk_and_other_candidates",
    )
} | {
    "test_cer_proxy_torch_pipeline.CudaPipeline.test_frozen_normalization",
    "test_cer_proxy_torch_pipeline.CudaPipeline.test_ties_blockers_cohort_and_wrong_to_wrong",
    "test_cer_proxy_torch_pipeline.CudaPipeline.test_locked_e2e",
    "test_cer_proxy_torch_gmpa.P5TensorTests.test_cuda_g3_cholesky_and_paired_sample",
    "test_cer_proxy_torch_risk.TorchRiskTests.test_cuda_archive_all_arms_and_p6",
}


class _Result(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.passed = set()

    def addSuccess(self, test):
        super().addSuccess(test)
        self.passed.add(test.id())


def _ids(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from _ids(item)
        else:
            yield item.id()


def discover():
    # Retain the original tests/ discovery root for legacy top-level imports.
    folder = Path(__file__).resolve().parent
    suite = unittest.TestLoader().discover(str(folder), pattern="test_*.py")
    ids = set(_ids(suite))
    modules = {f.stem for f in folder.glob("test_*.py")}
    if modules != {key.split(".")[0] for key in ids} or len(ids) != suite.countTestCases():
        raise RuntimeError("missing module, import failure or duplicate test ID")
    # Historical floors, not an exact total. Additional tests must also pass.
    original = sum(not key.startswith("test_cer_proxy_torch_") for key in ids)
    if original < 213 or len(ids)-original < 37 or not REQUIRED_CUDA <= ids:
        raise RuntimeError(f"incomplete suite: {original} legacy, {len(ids)-original} tensor, "
                           f"missing CUDA tests {sorted(REQUIRED_CUDA - ids)}")
    return suite, ids


def check_result(result, ids):
    if (not result.wasSuccessful() or result.testsRun != len(ids) or result.skipped
            or result.expectedFailures or result.passed != ids or not REQUIRED_CUDA <= result.passed):
        raise RuntimeError(f"incomplete regression: {len(result.passed)}/{len(ids)} passed, "
                           f"CUDA tests without success {sorted(REQUIRED_CUDA - result.passed)}")


def regression():
    runtime = dev.runtime("synthetic", "cuda:0", 8)
    arch = runtime["arch"]
    if (torch.cuda.current_device() != 0 or not arch["uuid"]
            or arch["visible"] != os.environ["CUDA_VISIBLE_DEVICES"]):
        raise RuntimeError("unexpected GPU binding")
    suite, ids = discover()
    result = unittest.TextTestRunner(verbosity=2, resultclass=_Result).run(suite)
    check_result(result, ids)
    print(f"Verified {len(ids)} successful test IDs including {len(REQUIRED_CUDA)} required CUDA cases")


def check_resources(folder, regions):
    path = folder/"resources.json"
    r = read(path)
    values = [r["cuda_peak_allocated_bytes"], r["cuda_peak_reserved_bytes"], r["cuda_stream_s"],
              r["transfer_bytes"]["h2d"], r["transfer_bytes"]["d2h"],
              *(r["cuda_intervals_s"][name] for name in regions)]
    if r["cuda_device"] != "cuda:0" or not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"missing or invalid CUDA evidence in {path}")
    print(folder.name, "peak bytes", r["cuda_peak_allocated_bytes"],
          "stream intervals", r["cuda_intervals_s"], "transfers", r["transfer_bytes"])


def evidence(root, audit):
    protocol = io.verify_lock(root)
    if protocol["plan"] != "synthetic" or protocol["runtime"]["device"] != "cuda:0":
        raise ValueError("expected the sealed small CUDA synthetic plan")
    link = digest(root/"locked.json")
    # Enumerate all required units even if an entire resource file was never written.
    for t in range(len(protocol["tasks"])):
        train = ["common_fit", "birth_statistics", "gmpa_fit"]
        if t:
            train.append("proposals_and_refits")
            check_resources(root/f"scores-T{t}", ["risk_"+arm for arm in io.ARMS])
            truth = audit/f"truth-T{t}"
            io.verify_unit(truth, link, truth.name)
            check_resources(truth, ["truth", "train_effects"])
        check_resources(root/f"T{t}", train)
        holdout = audit/f"holdout-T{t}"
        io.verify_unit(holdout, link, holdout.name)
        check_resources(holdout, ["holdout"])
    io.verify_unit(audit/"summary", link, "summary")
    summary = read(audit/"summary"/"summary.json")
    if summary["seal"] != link or summary["runtime"] != protocol["runtime"]:
        raise ValueError("summary does not match the sealed CUDA run")
    print("PASS: synthetic CUDA checks only", summary["carrier"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("tests")
    verify = sub.add_parser("evidence")
    verify.add_argument("root", type=Path)
    verify.add_argument("audit", type=Path)
    args = parser.parse_args()
    if args.command == "tests":
        regression()
    else:
        evidence(args.root, args.audit)
