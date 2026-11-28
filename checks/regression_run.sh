#!/bin/bash
# Short production-protocol REMD run (run_production.sh's flags, tiny lengths) plus a resume, for old-vs-new
# comparisons of a refactor:
#   checks/regression_run.sh REPLIX_ROOT OUT      # REPLIX_ROOT: the replix checkout to run
#   python checks/compare_runs.py OUT_A OUT_B
# Three systems of different sizes (one dimer) with ragged ladders, anneal starts, two full chunks and a short one,
# then the same command with a longer --time-ns (resume). Bitwise reproducible on a GPU only with deterministic XLA ops.
set -euo pipefail
export REPLIX_ROOT=$1
OUT=$2
source "$REPLIX_ROOT/sbatch/validation_common.sh"
export XLA_FLAGS=--xla_gpu_deterministic_ops=true
PDBS=${PDBS:-/network/scratch/t/tanc/replix-production/pdbs}
mkdir -p "$OUT"
printf 'Lys-Tyr-Tyr\nAce-Ala_Ace-Asp\nLys-Val-Gln\n' > "$OUT/batch.txt"
run() {  # run TIME_NS
  $JX -m replix.run_simulation --seq-file "$OUT/batch.txt" --seq-idx 0 1 2 --pdb-dir "$PDBS" \
    --out-root "$OUT/${FF:-gb99dms}" --n-states 6 5 6 --seeds 0 --time-ns "$1" --warmup-ns 0.002 \
    --forcefield "${FF:-gb99dms}" --swaps-per-frame 2 --no-frame-velocities --frames-per-chunk 8 \
    $PROTOCOL $FAST \
    --min-temp 295 --max-temp 1000 --temp-jitter --jitter-min-temp-mode 300 --jitter-min-temp-to 310 \
    --jitter-max-temp-lo 975 --com-r0-factor-jitter 2.2 2.4 \
    --min-chain-separation-nm 0.45 --start ppii --allow-cis-pro --anneal --anneal-heat-ps 2 --anneal-hold-ps 2 \
    --anneal-cool-ps 4 --production-name
}
run 0.02   # 40 iterations: chunks of 16, 16, 8
run 0.03   # resume to 60
[ -z "${EXTEND_NS:-}" ] || run "$EXTEND_NS"   # optional further resume
