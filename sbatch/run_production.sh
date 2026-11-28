#!/bin/bash
#SBATCH -J remd-prod
#SBATCH -o /network/scratch/t/tanc/replix-production/logs/%x_%A_%a.out
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH --partition=long
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 4
#SBATCH --open-mode=append
#SBATCH --get-user-env

# Production REMD: every system of a batch runs concurrently in one batch (replix.make_remd); each array task runs its batches one
# after another, phase by phase.
#   FF=gb99dms BATCH_DIR=/path/to/batches/gb99dms N_TASKS=80 sbatch --array=0-79 replix/sbatch/run_production.sh
# BATCH_DIR: the batches of one force field (FF: gb99dms or ff14sbonlysc) from scripts/allocate_batches.py, in
# phase<k>/ subdirectories (or *.txt directly in BATCH_DIR: one phase). Task i of N_TASKS (set explicitly, so a single
# task can be resubmitted with --array=i) runs every N_TASKS-th batch from the i-th of each phase in sorted order, all of
# phase 1 before phase 2 and so on, so the short systems finish first across the array.
# A batch file holds one system per line (Ace-Ala-...-Nme, uncapped ends charged; A_B for a dimer). Each batch_X.txt has a sidecar
# batch_X.json from the allocator, {"n_states": int or [one int per system, in file order], "time_ns": float,
# "frame_interval": steps} (frame_interval a multiple of the 125-step swap interval; the allocator decides batch
# composition and these, nothing is checked here). Every system's replicas are topped up to the batch's largest
# n_states, so the batch costs max(n_states) replicas per system.
# Protocol (validation_common.sh's PROTOCOL / FAST, swaps every 125 steps), one run per system (seed $SEED, default 0), anneal starts
# (heat 100 / hold 800 / cool 600 ps in 4 fs steps, 1.5 ns; the 1000 K hold is 2 fs, so 400 ps of real time),
# no warmup (burn-in decided after), frames at every rung without velocities. Per-system draws from the stable hash of
# the system name (shared by all seeds): ladder T_min triangular on 295-310 K peaking at 300 K, T_max with density
# rising linearly over 975-1000 K; COM sphere uniform on 2.2-2.4 x (Rg_A + Rg_B) for dimers, at least 2.5 nm.
# --start ppii (from 2026-11-10): minimization starts from backbone.production_start of the PDB (PPII phi/psi, rotamers
# relieved), not tleap's extended chain, whose overlaps jammed ~0.2% of systems at the post-minimization geometry check;
# batches begun before resume unchanged (start is not compared on a resume). --allow-cis-pro: the post-minimization
# check accepts a cis X-Pro (unrestrained, a valid state; one gb99dms phase-2 batch had Ace-Pro minimize to cis).
# scripts/build_production_pdbs.py builds missing PDBs (tleap) into $PDBS at runtime.
# SEED (default 0): only for a re-run of a system whose seed-0 run blew up; give it its own OUT (the .done md5
# does not include the seed), and flatten it with the same SEED.
# Output: $DATA_OUT/$FF/data/remd/<system>_seed$SEED (DATA_OUT defaults to OUT; logs, PDBs and status stay in OUT). A finished
# batch leaves $OUT/$FF/status/<phase>_<batch>.done holding the md5 of its .txt + .json and is skipped while they match
# (a marker from another allocation or a TIME_NS run in the same OUT/FF does not count, the batch reruns);
# a failed one (blow-up or any other error) leaves .failed, and the task moves on to its next batch (failed batches are
# skipped on resubmit unless RETRY_FAILED=1); 3 failures in a row end the task (likely not the batch's fault). Resumable:
# resubmit a task (same FF / BATCH_DIR / N_TASKS / --array index) to continue the batch the time limit cut, from its last
# checkpoint (chunks of 800 iterations, 0.4 ns at 4 fs). No automatic requeue.
# Smoke test: OUT=/network/scratch/t/tanc/replix-production/smoke TIME_NS=0.02 \
#   EXTRA="--anneal-heat-ps 2 --anneal-hold-ps 2 --anneal-cool-ps 4" FF=gb99dms BATCH_DIR=... N_TASKS=1 \
#   sbatch -t 2:00:00 --partition=main --array=0 replix/sbatch/run_production.sh
source "${REPLIX_ROOT:-${REPLIX_PARENT:-/home/mila/t/tanc/md-runner}/replix}/sbatch/validation_common.sh"
: "${FF:?set FF (gb99dms or ff14sbonlysc)}" "${BATCH_DIR:?set BATCH_DIR}" "${N_TASKS:?set N_TASKS (array size)}"
OUT=${OUT:-/network/scratch/t/tanc/replix-production}
PDBS=${PDBS:-$OUT/pdbs}
DATA_OUT=${DATA_OUT:-$OUT}
MD=${MD:-/network/scratch/t/tanc/micromamba/envs/md-runner/bin/python}  # tleap
STATUS=$OUT/$FF/status
mkdir -p "$OUT/logs" "$STATUS" "$DATA_OUT/$FF"
TASK=$SLURM_ARRAY_TASK_ID
(( TASK < N_TASKS )) || { echo "task $TASK >= N_TASKS $N_TASKS: would rerun another task's batches"; exit 1; }
echo "Node $HOSTNAME  $FF  task $TASK of $N_TASKS: $BATCH_DIR -> $DATA_OUT/$FF"
nvidia-smi -L

run_batch() {  # run_batch BATCH_TXT
  local batch=$1 batch_ns frames n time_ns nsys
  read -r batch_ns frames n <<< "$($JX -c 'import json, sys; d = json.load(open(sys.argv[1])); n = d["n_states"]
print(float(d["time_ns"]), int(d["frame_interval"]), *(int(x) for x in (n if isinstance(n, list) else [n])))' \
    "${batch%.txt}.json")"
  [ -n "$n" ] || { echo "bad sidecar ${batch%.txt}.json"; return 1; }
  PATH=$(dirname $MD):$PATH $MD "$REPLIX_ROOT/scripts/build_production_pdbs.py" "$batch" "$PDBS" || { echo "PDB build failed"; return 1; }
  time_ns=${TIME_NS:-$batch_ns}
  nsys=$(wc -w < "$batch")
  echo "$nsys systems, n_states $n, $time_ns ns, frames every $frames steps"
  $JX -m replix.run_simulation --seq-file "$batch" --seq-idx $(seq -s " " 0 $((nsys - 1))) --pdb-dir "$PDBS" \
    --out-root "$DATA_OUT/$FF" --n-states $n --seeds "${SEED:-0}" --time-ns "$time_ns" --warmup-ns 0 --forcefield "$FF" \
    --swaps-per-frame $((frames / 125)) --no-frame-velocities \
    $PROTOCOL $FAST \
    --min-temp 295 --max-temp 1000 --temp-jitter --jitter-min-temp-mode 300 --jitter-min-temp-to 310 \
    --jitter-max-temp-lo 975 --com-r0-factor-jitter 2.2 2.4 \
    --min-chain-separation-nm 0.45 --start ppii --allow-cis-pro --anneal --anneal-heat-ps 100 --anneal-hold-ps 800 --anneal-cool-ps 600 \
    --production-name $EXTRA
}

mapfile -t PHASES < <(find "$BATCH_DIR" -mindepth 1 -maxdepth 1 -type d -name 'phase*' | sort -V)
[ ${#PHASES[@]} -gt 0 ] || PHASES=("$BATCH_DIR")
n_run=0 n_failed=0 in_a_row=0
for phase_dir in "${PHASES[@]}"; do
  phase=$(basename "$phase_dir")
  mapfile -t BATCHES < <(ls "$phase_dir"/*.txt | sort)
  for ((j = TASK; j < ${#BATCHES[@]}; j += N_TASKS)); do
    batch=${BATCHES[$j]}
    tag=${phase}_$(basename "${batch%.txt}")
    sum=$(cat "$batch" "${batch%.txt}.json" | md5sum | cut -d" " -f1)
    grep -qs "^$sum${TIME_NS:+ $TIME_NS}\$" "$STATUS/$tag.done" && continue
    [ -e "$STATUS/$tag.failed" ] && [ -z "$RETRY_FAILED" ] && { echo "skip $tag: failed before"; continue; }
    echo "=== $(date -Is) $tag: $batch"
    run_batch "$batch"
    status=$?
    echo "=== $(date -Is) $tag: exit status $status"
    if [ $status -eq 0 ]; then
      rm -f "$STATUS/$tag.failed"
      echo "$sum${TIME_NS:+ $TIME_NS}" > "$STATUS/$tag.done"
      echo "$SLURM_JOB_ID $(date -Is)" >> "$STATUS/$tag.done"
      n_run=$((n_run + 1)) in_a_row=0
    else
      echo "$SLURM_JOB_ID $(date -Is) exit $status" >> "$STATUS/$tag.failed"
      n_failed=$((n_failed + 1)) in_a_row=$((in_a_row + 1))
      [ $in_a_row -ge 3 ] && { echo "3 failed batches in a row, stopping"; exit 1; }
    fi
  done
done
echo "task $TASK done: $n_run batches run, $n_failed failed"
[ $n_failed -eq 0 ]
