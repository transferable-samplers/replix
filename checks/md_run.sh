#!/bin/bash
# Short plain-MD run (run_simulation --mode md) with the production integrator flags, plus a resume, then a look at
# what it wrote; needs a GPU (the Pallas kernels):  checks/md_run.sh OUT
# Environment: PDBS (default: examples/), PYTHON (default python).
set -euo pipefail
OUT=$1
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PYTHON=${PYTHON:-python}
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT"
printf 'Ace-Ala-Nme\nAce-Ala_Ace-Asp\n' > "$OUT/batch.txt"
run() {  # run TIME_NS
  $PYTHON -m replix.run_simulation --mode md --temperature 300 --seq-file "$OUT/batch.txt" --seq-idx 0 1 \
    --pdb-dir "${PDBS:-$ROOT/examples}" --out-root "$OUT/gb99dms" --seeds 0 1 --time-ns "$1" --warmup-ns 0.002 \
    --forcefield gb99dms --steps-per-frame 250 --frames-per-chunk 16 \
    --timestep-fs 4 --hot-timestep-fs 3.75 3.5 3.25 3 2.75 2.5 2.25 2 \
    --timestep-cutoff-k 300 341 391 454 533 634 768 948 --hydrogen-mass 3 --constraints HBonds --friction 1.0 \
    --dtype mixed --com-restraint --min-chain-separation-nm 0.45 --start ppii --allow-cis-pro \
    --pair-mode pallas --bonded pallas --constraint-sweeps 0 --constraint-tolerance 1e-6 --constraint-kernel float32 \
    --anneal --anneal-heat-ps 2 --anneal-hold-ps 2 --anneal-cool-ps 4
}
run 0.02   # 20 frames, 250 steps apart: chunks of 16 and 4
run 0.04   # resume to 40
$PYTHON - "$OUT/gb99dms/data/md" <<'PY'
import sys, glob, numpy as np
for d in sorted(glob.glob(sys.argv[1] + "/*")):
    cs = [np.load(f) for f in sorted(glob.glob(d + "/chunks/*.npz"))]
    its = np.concatenate([c["iterations"] for c in cs]); pos = np.concatenate([c["positions"] for c in cs])
    U = np.concatenate([c["potential"] for c in cs])
    ok = np.array_equal(its, np.arange(41)) and pos.shape[:2] == (41, 1) and np.all(np.isfinite(pos)) and np.all(np.isfinite(U))
    print("PASS" if ok else "FAIL", d.split("/")[-1], "iterations", its[0], "-", its[-1], "frames", pos.shape, "U", U[:, 0].round(0)[[0, -1]])
PY
