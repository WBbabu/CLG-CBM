#!/usr/bin/env bash
# Stage I server operations, invoked from the repository root. No downloads.
set -euo pipefail
mode=${1:?use inputs, fit, verify, audit or report}
plan=${2:-}
: "${PROXY_OUT:?set the shared parent directory of this four-trajectory series}"
[[ -f run_cer_proxy.py && -f tests/__init__.py && "$PROXY_OUT" = /* ]] || {
  echo "Run in the repository root with an absolute PROXY_OUT" >&2
  exit 2
}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD" PYTHONOPTIMIZE=0 PYTHONUNBUFFERED=1
if [[ $mode != report && ! ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]]; then
  echo "Expose a single physical GPU index at launch" >&2
  exit 2
fi
case "$mode:$plan" in
  inputs:|report:) job=$mode ;;
  fit:*|verify:*|audit:*)
    case "$plan" in
      long1993|long1994|long1995|short1993) job=$plan ;;
      *) echo "Expected one of the four registered plans" >&2; exit 2 ;;
    esac ;;
  *) echo "Invalid mode or plan" >&2; exit 2 ;;
esac
mkdir -p "$PROXY_OUT/logs"
log="$PROXY_OUT/logs/$job-$mode.log"
exec 9>"$PROXY_OUT/logs/$job.lock"
flock -n 9 || { echo "Another $job process is running" >&2; exit 1; }
step=start
trap 'rc=$?; printf "%s %s device=%s step=%s exit=%s\n" "$mode" "$plan" "${CUDA_VISIBLE_DEVICES:-none}" "$step" "$rc" | tee -a "$log" >&2' EXIT

run() {
  step=$1
  shift
  printf "%s step=%s device=%s\n" "$(date -Is)" "$step" "${CUDA_VISIBLE_DEVICES:-none}" | tee -a "$log"
  python -B "$@" 2>&1 | tee -a "$log"
}

r="$PROXY_OUT/$plan"
a="$PROXY_OUT/audit-$plan"
if [[ $mode == inputs || $mode == fit || $mode == audit ]]; then
  : "${CIFAR_ROOT:?set the directory containing cifar-100-python}"
  : "${CLIP_VIT_B16:?set the path of the local OpenAI ViT-B/16 file}"
  data=(--data-root "$CIFAR_ROOT" --checkpoint "$CLIP_VIT_B16" --concept-dir "$PWD/data/cifar100")
fi
case "$mode" in
  inputs)
    # Two separate processes must reproduce the image and text fingerprints.
    for pass in 1 2; do
      step="inputs-$pass"
      result=$(python -B -m tests.cer_proxy_cuda_preflight "${data[@]}" | tee -a "$log" | grep '^INPUTS ')
      echo "$result"
      if [[ $pass == 1 ]]; then first=$result; else
        [[ $result == "$first" ]] || { echo "Unstable CLIP fingerprint" >&2; exit 1; }
      fi
    done ;;
  fit)
    if [[ ! -e $r ]]; then
      run prepare run_cer_proxy.py prepare --device cuda:0 --chunk 8 --run-name "$plan" \
        --root "$r" --plan "$plan" --checkpoint "$CLIP_VIT_B16"
    fi
    if [[ ! -e $r/locked.json ]]; then
      run trace run_cer_proxy.py trace --root "$r" "${data[@]}"
      run score run_cer_proxy.py score --root "$r"
      run seal run_cer_proxy.py seal --root "$r"
    fi
    run verify audit_cer_proxy.py verify --device cuda:0 --root "$r" ;;
  verify)
    run verify audit_cer_proxy.py verify --device cuda:0 --root "$r" ;;
  audit)
    for role in truth holdout; do
      run "$role" audit_cer_proxy.py "$role" --root "$r" --report "$a" "${data[@]}"
    done
    if [[ ! -e $a/summary ]]; then
      run summarize audit_cer_proxy.py summarize --root "$r" --report "$a"
    fi
    run verify-summary - "$r" "$a" <<'PY'
from pathlib import Path
import sys
from utils import cer_proxy_io as io
io.verify_unit(Path(sys.argv[2])/"summary", io.digest(Path(sys.argv[1])/"locked.json"), "summary")
PY
    ;;
  report)
    run compare - "$PROXY_OUT" <<'PY'
import json
import sys
from pathlib import Path
from utils import cer_proxy_io as io
from utils.cer_proxy_analysis import compare
from utils.cer_proxy_device import common_protocol
from utils.cer_proxy_stream import REAL_PLANS

base = Path(sys.argv[1])
summaries = []
for plan in REAL_PLANS:
    root, audit = base/plan, base/("audit-"+plan)
    p = io.verify_lock(root, bind=False)
    link = io.digest(root/"locked.json")
    io.verify_unit(audit/"summary", link, "summary")
    s = io.read(audit/"summary"/"summary.json")
    if (s["seal"] != link or s["plan"] != plan or p["plan"] != plan or
            s["runtime"] != p["runtime"] or s["protocol"] != common_protocol(p)):
        raise ValueError("inconsistent summary for "+plan)
    summaries.append(s)
result = compare(summaries)
target = base/"compare.json"
if target.exists():
    if io.read(target) != result:
        raise ValueError("existing comparison differs from sealed inputs")
else:
    io.save(target, result)
for s in summaries:
    print(s["plan"], json.dumps(s["carrier"]))
    for arm in io.ARMS:
        raw, guard = s["overall"][arm], s["guarded"][arm]
        print(arm, "mae/regret/reverse", raw["mae"], raw["normalized"], raw["reverse_rate"],
              "guarded net old/new, NO delta", guard["old_net"], guard["new_net"], guard["no_delta"])
    print("choices", s["opportunity"]["guarded"], "5-to-20", s["extension"])
print(json.dumps({k: result[k] for k in ("mechanism","scope","checks","mean_regret","automatic_advance")}))
print(target)
PY
    ;;
esac
