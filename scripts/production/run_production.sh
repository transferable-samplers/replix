#!/bin/bash
# The production REMD protocol for one batch of systems, every system of the batch in one replix.make_remd:
#   scripts/production/run_production.sh SEQ_FILE PDB_DIR OUT
# SEQ_FILE: one system per line (Ace-Ala-Lys-Nme, uncapped ends charged; A_B for a dimer), with the allocator's sidecar
#   next to it, <SEQ_FILE without .txt>.json: {"n_states": int or one per system, "time_ns": float, "frame_interval":
#   steps, a multiple of the 125-step swap interval} (scripts/production/allocate_batches.py writes both).
# PDB_DIR: <system>.pdb for every system (scripts/production/build_production_pdbs.py builds them with tleap).
# OUT: runs go to OUT/data/remd/<system>_seed$SEED. Rerunning the same command resumes from the last checkpoint.
# Environment: FF (gb99dms, the default, or ff14sbonlysc), SEED (default 0), EXTRA (flags appended after the protocol's,
#   so they override it: EXTRA="--time-ns 0.02" for a smoke test), PYTHON (default python, with replix installed).
# Protocol: ladder from 295-310 K (peaking at 300 K) to 975-1000 K, drawn per system; timestep 4 fs sqrt(300 K / T)
#   in 0.25 fs tiers down to 2 fs; swaps every 125 steps; HBonds, hydrogen mass 3 Da, Langevin 1/ps; COM sphere for
#   dimers at 2.2-2.4 x (Rg_A + Rg_B); starts from a PPII backbone, minimized, annealed 100 / 800 / 600 ps at 1000 K;
#   no warmup; frames at every rung without velocities; chunks of 800 iterations; the Pallas kernels (needs a GPU).
set -euo pipefail
SEQ_FILE=$1 PDB_DIR=$2 OUT=$3
PYTHON=${PYTHON:-python}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
read -r TIME_NS FRAME_STEPS N_STATES <<< "$($PYTHON -c 'import json, sys
d = json.load(open(sys.argv[1])); n = d["n_states"]
print(float(d["time_ns"]), int(d["frame_interval"]), *(n if isinstance(n, list) else [n]))' "${SEQ_FILE%.txt}.json")"
SWAPS_PER_FRAME=$((FRAME_STEPS / 125))
# shellcheck disable=SC2046,SC2086
$PYTHON -m replix.run_simulation --seq-file "$SEQ_FILE" --seq-idx $(seq -s " " 0 $(($(wc -w < "$SEQ_FILE") - 1))) \
  --pdb-dir "$PDB_DIR" --out-root "$OUT" --forcefield "${FF:-gb99dms}" --seeds "${SEED:-0}" \
  --n-states $N_STATES --time-ns "$TIME_NS" --warmup-ns 0 \
  --steps-per-swap 125 --swaps-per-frame "$SWAPS_PER_FRAME" --frames-per-chunk $((800 / SWAPS_PER_FRAME)) \
  --no-frame-velocities \
  --min-temp 295 --max-temp 1000 --temp-jitter --jitter-min-temp-mode 300 --jitter-min-temp-to 310 \
  --jitter-max-temp-lo 975 \
  --timestep-fs 4 --hot-timestep-fs 3.75 3.5 3.25 3 2.75 2.5 2.25 2 --timestep-cutoff-k 300 341 391 454 533 634 768 948 \
  --hydrogen-mass 3 --constraints HBonds --friction 1.0 --dtype mixed \
  --com-restraint --com-r0-factor-jitter 2.2 2.4 --min-chain-separation-nm 0.45 --start ppii --allow-cis-pro \
  --anneal --anneal-heat-ps 100 --anneal-hold-ps 800 --anneal-cool-ps 600 \
  --pair-mode pallas --bonded pallas --constraint-sweeps 0 --constraint-tolerance 1e-6 --constraint-kernel float32 \
  ${EXTRA:-}
