# Shared protocol settings (sourced by run_production.sh).
# Production REMD protocol: 300-1000 K geometric ladder, n = ceil(1.55 sqrt(atoms)) rungs, HMR 3, HBonds, timestep
# dt(T) = 4 fs sqrt(300 K / T) rounded down to 0.25 fs (constant distance moved per step, v ~ sqrt(T)): 4 fs at 300 K,
# 3.75 to 341, 3.5 to 391, 3.25 to 454, 3 to 533, 2.75 to 634, 2.5 to 768, 2.25 to 948, 2 fs above (cutoff
# 4800/dt^2 K, floored; 2026-10-28, after two blow-ups at ~710 K on 3 fs). Neighbouring rungs on different timesteps
# exchange as if they sampled the same Hamiltonian, which biases the pair (Shirts ensemble check: an effective-
# temperature error of ~1.4% across a 4 -> 3 fs boundary); the bias scales with the
# change in dt^2, so 0.25 fs steps keep it small.
# Before: 0.25 fs tiers every 75 K, 4 fs to 450 K ... 2 fs above 975 K (2026-10-27); 4 / 3.5 / 3 / 2.5 / 2 fs at
# 450 / 600 / 700 / 850 K (2026-10-26); 4 / 3 / 2 fs at 500 / 700 K (round 2).
# Swaps every 125 steps (0.5 ps), Langevin 1/ps, chirality + non-X-Pro omega restraints, COM restraint for
# dimers, replix fp32 fast path (Pallas pairs / bonded, float32 constraint kernel iterated to 1e-6, whole chunks on the device).
# Starts: every replica from the minimized PDB structure (all X-Pro trans); seeds differ only in their random streams.
# REPLIX_ROOT: the replix checkout to run (the package is its src/replix). Default: $REPLIX_PARENT/replix, with
# REPLIX_PARENT (the directory holding the checkout, also the working directory) defaulting to the md-runner checkout.
REPLIX_PARENT=${REPLIX_PARENT:-/home/mila/t/tanc/md-runner}
REPLIX_ROOT=${REPLIX_ROOT:-$REPLIX_PARENT/replix}
cd "$REPLIX_PARENT"
export PYTHONPATH=$REPLIX_ROOT/src
export XLA_PYTHON_CLIENT_PREALLOCATE=false
JX=${JX:-/home/mila/t/tanc/transferable-samplers-atong01/.venv-jax/bin/python}
VAL=${VAL:-/network/scratch/t/tanc/replix-validation}
PDB_DIR=$VAL/pdbs
SEQ_FILE=$REPLIX_ROOT/sequences/validation.txt  # MAPQTIAT, YYDPETGTWY, KR/ED 12x12 pair, 20x20 pair
REIMER_FILE=$REPLIX_ROOT/sequences/reimer_5.txt
FORCEFIELDS=(gb99dms ff14sbonlysc)

PROTOCOL="--min-temp 300 --max-temp 1000 --timestep-fs 4 --hot-timestep-fs 3.75 3.5 3.25 3 2.75 2.5 2.25 2 --timestep-cutoff-k 300 341 391 454 533 634 768 948 --hydrogen-mass 3
  --steps-per-swap 125 --constraints HBonds --friction 1.0 --dtype mixed --com-restraint"
FAST="--pair-mode pallas --bonded pallas --constraint-sweeps 0 --constraint-tolerance 1e-6 --constraint-kernel float32"

# n_states SEQ: ceil(1.55 sqrt(atoms)) for $PDB_DIR/SEQ.pdb
n_states() {
  local atoms
  atoms=$(grep -c '^ATOM\|^HETATM' "$PDB_DIR/$1.pdb")
  awk -v n="$atoms" 'BEGIN { x = 1.55 * sqrt(n); print (x == int(x)) ? x : int(x) + 1 }'
}
