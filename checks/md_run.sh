#!/bin/bash
# Short plain-MD run (run_simulation --mode md) with the production integrator flags, plus a resume, then a look at
# what it wrote:  checks/md_run.sh REPLIX_ROOT OUT
set -euo pipefail
export REPLIX_ROOT=$1
OUT=$2
source "$REPLIX_ROOT/sbatch/validation_common.sh"
PDBS=${PDBS:-/network/scratch/t/tanc/replix-production/pdbs}
mkdir -p "$OUT"
printf 'Lys-Tyr-Tyr\nAce-Ala_Ace-Asp\nLys-Val-Gln\n' > "$OUT/batch.txt"
run() {  # run TIME_NS
  $JX -m replix.run_simulation --mode md --temperature 300 --seq-file "$OUT/batch.txt" --seq-idx 0 1 2 \
    --pdb-dir "$PDBS" --out-root "$OUT/gb99dms" --seeds 0 1 --time-ns "$1" --warmup-ns 0.002 --forcefield gb99dms \
    --steps-per-frame 250 --frames-per-chunk 16 ${PROTOCOL/--steps-per-swap 125/} $FAST \
    --min-chain-separation-nm 0.45 --start ppii --allow-cis-pro --anneal --anneal-heat-ps 2 --anneal-hold-ps 2 \
    --anneal-cool-ps 4 --production-name
}
run 0.02   # 20 frames, 250 steps apart: chunks of 16 and 4
run 0.04   # resume to 40
$JX - "$OUT/gb99dms/data/md" <<'PY'
import sys, glob, numpy as np
for d in sorted(glob.glob(sys.argv[1] + "/*")):
    cs = [np.load(f) for f in sorted(glob.glob(d + "/chunks/*.npz"))]
    its = np.concatenate([c["iterations"] for c in cs]); pos = np.concatenate([c["positions"] for c in cs])
    U = np.concatenate([c["potential"] for c in cs])
    ok = np.array_equal(its, np.arange(41)) and pos.shape[:2] == (41, 1) and np.all(np.isfinite(pos)) and np.all(np.isfinite(U))
    print("PASS" if ok else "FAIL", d.split("/")[-1], "iterations", its[0], "-", its[-1], "frames", pos.shape, "U", U[:, 0].round(0)[[0, -1]])
PY
