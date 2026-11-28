# Production

`python -m replix.run_simulation` is the production pipeline: PDBs in, chunk files out. It is a caller of `rx.make_remd` / `rx.make_md` like any other (see [Usage](usage.md)), adding minimization, anneal starts, checkpoints and resume around them.

> `scripts/production/run_production.sh` wraps `run_simulation` with the production protocol (see [Production Protocol](#production-protocol)). The flags below are documented in full by `python -m replix.run_simulation --help`.

## Pipeline

For each batch of sequences (one run per sequence and seed, all batched in one `make_remd`):

1. **Build**: `build_system` per sequence, padded to the largest with ghost atoms (`make_spec`, `--atom-multiple`).
2. **Minimize**: float64 L-BFGS with the constrained bonds held (`minimize_with_constraints`), every system through one compiled function of the padded batch; optionally starting from a PPII backbone (`--start ppii`) and with the chains of a dimer pulled apart first (`--min-chain-separation-nm`). The result is checked (all-L, trans omega; `--allow-cis-pro` accepts a cis X-Pro) and written to `start.pdb`.
3. **Anneal** (optional, `--anneal`): every replica gets its own anneal (`md.anneal`), heated from the bottom rung to `--anneal-temp`, held, then cooled linearly to its own rung, with the production integrator, NaN retries and blow-up check. Each replica starts REMD from its last frame and velocities (`anneal_snapshot.pdb`).
4. **Warmup** (`--warmup-ns`, 0 for none): REMD on the warmup streams, recording nothing.
5. **Production**: `--frames-per-chunk` frames per `run` call, after which the chunk is written and the sampler checkpointed.

`--mode md` runs the same pipeline with one replica per run at `--temperature` through `make_md`.

## Usage

```bash
# REMD: both example systems in one batch, two seeds each
printf 'Ace-Ala-Nme\nAce-Ala_Ace-Asp\n' > sequences.txt
python -m replix.run_simulation --seq-file sequences.txt --seq-idx 0 1 --pdb-dir examples \
  --out-root ROOT --forcefield gb99dms --n-states 6 --min-temp 300 --max-temp 1000 --seeds 0 1 \
  --timestep-fs 4 --hydrogen-mass 3 --steps-per-swap 125 --swaps-per-frame 20 --time-ns 1 --com-restraint --anneal

# MD: one replica per run at 300 K
python -m replix.run_simulation --mode md --temperature 300 --seq-file sequences.txt --seq-idx 0 1 \
  --pdb-dir examples --out-root ROOT --forcefield gb99dms --seeds 0 1 --timestep-fs 4 --hydrogen-mass 3 \
  --steps-per-frame 250 --frames-per-chunk 1000 --time-ns 1
```

`--seq-file` holds one system per line (`Ace-Ala-Lys-Nme`, or two chains joined by `_` for a dimer), and `--pdb-dir` a flat directory of `<sequence>.pdb`.

?> `--n-states` takes one integer for every sequence or one per `--seq-idx`. Every sequence's replicas are topped up to the largest count with throwaway copies, so batch sequences of similar size and `n_states`.

!> `--time-ns` and `--warmup-ns` must be whole numbers of iterations (`--steps-per-swap` steps of `--timestep-fs`); anything else is an error rather than a silently shorter run.

### Resuming

Rerunning the same command continues from the last checkpoint, exactly, and exits at once if the runs have already reached `--time-ns`. Raising `--time-ns` extends the runs, giving the same result as having asked for the longer run in the first place.

!> A resume with different protocol settings (recorded in `run_settings.json`) is refused. `--start` and `--allow-cis-pro` only apply when a run starts, so they are not compared.

### Speed

The production configuration uses every fused kernel (GPU only):

```bash
--dtype mixed --pair-mode pallas --bonded pallas --constraint-kernel float32 \
  --constraint-sweeps 0 --constraint-tolerance 1e-6
```

`--frames-per-chunk` trades fewer returns to the host against more work lost to a killed job.

## Output

One directory per (sequence, seed) run, `<out-root>/data/remd/<sequence>_seed<s>` (`data/md` for MD):

- `run_settings.json` — every argument, the rung count and ladder, the COM restraint radius, and the replix commit.
- `temperatures.txt`, `swap_rates.txt` (cumulative, rewritten every chunk), `progress.tsv` (a line per chunk).
- `start.pdb` — the minimized structure; `anneal_snapshot.pdb` — the anneal starts, one model per rung.
- `checkpoint.npz` — the sampler state.
- `chunks/chunk_<first iteration>.npz`:
  - `iterations`, `states` (rung held by each replica), `potential` (kJ/mol), `accepted` / `proposed` (neighbour swaps);
  - `frame_iterations`, `positions` / `velocities` (n_frames, n_states, n_atoms, 3) float32, **demultiplexed by rung** (`--frame-states` keeps only the coldest; `--no-frame-velocities` records no velocities);
  - `nan_iterations` / `nan_states` / `nan_attempts` — every propagation attempt that came back NaN and was retried.

---

## Production Protocol

`scripts/production/run_production.sh` runs one batch with the protocol the production dataset used:

```bash
scripts/production/run_production.sh BATCH.txt PDB_DIR OUT      # FF=gb99dms (default) or ff14sbonlysc; SEED=0
```

`BATCH.txt` holds one system per line, and `BATCH.json` next to it the batch's `n_states`, `time_ns` and `frame_interval`. Runs go to `OUT/data/remd/<system>_seed<s>`; rerunning the command resumes. The script is plain bash around one `python -m replix.run_simulation` call: scheduling it (Slurm arrays, retries) is left to the caller.

| Setting | Value |
|---|---|
| Ladder | Geometric, T_min triangular on 295-310 K (mode 300), T_max rising on 975-1000 K, drawn per sequence |
| Rungs | ceil(1.55 sqrt(atoms)), plus one with a small probability |
| Timestep | 4 fs at 300 K, tiers of 0.25 fs down to 2 fs above 948 K (dt ∝ sqrt(300 / T)) |
| Integrator | Langevin 1/ps, HBonds, HMR 3 Da, swaps every 125 steps |
| Dimers | COM restraint at 2.2-2.4 × (Rg_A + Rg_B) drawn per sequence, at least 2.5 nm, k = 1000 kJ/mol/nm² |
| Starts | PPII + rotamers, minimized, anneal 100 / 800 / 600 ps at 1000 K; no warmup |
| Length | 12.5 ns up to 24 residues, else 25 ns; 250 frames per rung, no velocities |
| Chunks | 800 iterations (0.4 ns) per sampler call and checkpoint |
| Kernels | `mixed` precision, Pallas pairs, bonded and constraints |

- `scripts/production/allocate_batches.py` — groups systems by force field, phase, run length and `n_states`, sorts them by padded atoms and cuts batches against a `n_systems × n_states × atoms²` budget. Writes `batch_XXXXX.txt` + `.json` sidecars.
- `scripts/production/build_production_pdbs.py` — builds missing PDBs for a batch with tleap (needs AmberTools).

### Reproducing the dataset

This release runs the same protocol as the production dataset; it does not reproduce it bit for bit. The dataset was generated without `--xla_gpu_deterministic_ops`, so its GPU runs were not bitwise reproducible to begin with, and the release draws the anneal's random numbers from different streams.

> The dataset was generated with replix commit `<COMMIT TO BE FILLED IN>`; every run directory of the dataset records it as `replix_commit` in `run_settings.json`.
