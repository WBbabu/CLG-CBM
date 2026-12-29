#!/usr/bin/env bash
# Synthetic-only CUDA acceptance. Run from the repository root, one visible GPU.
set -euo pipefail
step=setup
trap 'rc=$?; printf "CUDA check device=%s step=%s exit=%d\n" "${CUDA_VISIBLE_DEVICES:-unset}" "$step" "$rc" >&2' EXIT
: "${CUDA_VISIBLE_DEVICES:?select one GPU in the launch environment}"
if [[ $# -ne 1 || ! -f run_cer_proxy.py || ! -f tests/__init__.py || ! $CUDA_VISIBLE_DEVICES =~ ^[0-9]+$ ]]; then
  echo "From the repository root: CUDA_VISIBLE_DEVICES=0 bash tests/cer_proxy_cuda_verify.sh NEW_DIR" >&2
  exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$PWD" PYTHONOPTIMIZE=0 CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -- "$1"
out=$(cd -- "$1" && pwd)
R="$out/learner"
A="$out/auditor"

run() {
  step=$1
  local log=$2
  shift 2
  echo "CUDA check device=$CUDA_VISIBLE_DEVICES step=$step"
  python -B "$@" 2>&1 | tee -a "$out/$log"
}

run environment environment.log - <<'PY'
import sys
import clip
import numpy, scipy, sklearn, threadpoolctl, torch, torchvision
from utils import cer_proxy_device as dev

runtime = dev.runtime("synthetic", "cuda:0", 8)
print(sys.version)
print(runtime)
print("numpy scipy sklearn threadpoolctl torchvision",
      numpy.__version__, scipy.__version__, sklearn.__version__,
      threadpoolctl.__version__, torchvision.__version__)
print("OpenAI CLIP entry points:", clip.load.__name__, clip.tokenize.__name__)
with dev.Meter("cuda:0") as t:
    with dev.region("fp64_probe"):
        x = dev.tensor(numpy.eye(512), "cuda:0")
        y = x @ x.T
        assert y.is_cuda and torch.equal(y, x)
        dev.host(y)
print(t.report())
PY

run solvers environment.log -m tests.cer_proxy_cuda_preflight
run tests tests.log -m tests.cer_proxy_cuda_accept tests
step=scale
python -B -m tests.cer_proxy_cuda_scale --device cuda:0 --chunk 8 | tee "$out/scale.jsonl"
run prepare cli.log run_cer_proxy.py prepare --root "$R" --device cuda:0 --plan synthetic --run-name gpu-check
run stop cli.log run_cer_proxy.py trace --root "$R" --stop-after 0
[[ -f "$R/T0/manifest.json" && ! -e "$R/T1" ]]
run resume cli.log run_cer_proxy.py trace --root "$R"
run score cli.log run_cer_proxy.py score --root "$R"
run seal cli.log run_cer_proxy.py seal --root "$R"
run verify cli.log audit_cer_proxy.py verify --root "$R"
for mode in truth holdout summarize; do
  run "$mode" cli.log audit_cer_proxy.py "$mode" --root "$R" --report "$A"
done
run evidence check.log -m tests.cer_proxy_cuda_accept evidence "$R" "$A"
