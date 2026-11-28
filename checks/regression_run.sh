#!/bin/bash
# Short production-protocol REMD run (scripts/production/run_production.sh with tiny lengths) plus a resume, for
# old-vs-new comparisons of a refactor; needs a GPU (the protocol uses the Pallas kernels):
#   checks/regression_run.sh OUT          # runs this checkout (its src/ first on PYTHONPATH)
#   python checks/compare_runs.py OUT_A OUT_B
# The two shipped systems (one a dimer) with ragged ladders, anneal starts, a short warmup, two full chunks and a short
# one, then the same command with a longer run (resume). Bitwise reproducible on a GPU only with deterministic XLA ops.
# Environment: PDBS (default: examples/), FF (default gb99dms), EXTEND_NS (a further resume), PYTHON.
set -euo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
SHORT="--warmup-ns 0.002 --frames-per-chunk 8 --anneal-heat-ps 2 --anneal-hold-ps 2 --anneal-cool-ps 4"
mkdir -p "$OUT"
printf 'Ace-Ala-Nme\nAce-Ala_Ace-Asp\n' > "$OUT/batch.txt"
run() {  # run TIME_NS
  echo "{\"n_states\": [5, 6], \"time_ns\": $1, \"frame_interval\": 250}" > "$OUT/batch.json"
  EXTRA="$SHORT" "$ROOT/scripts/production/run_production.sh" "$OUT/batch.txt" "${PDBS:-$ROOT/examples}" \
    "$OUT/${FF:-gb99dms}"
}
run 0.02   # 40 iterations: chunks of 16, 16, 8
run 0.03   # resume to 60
[ -z "${EXTEND_NS:-}" ] || run "$EXTEND_NS"   # optional further resume
