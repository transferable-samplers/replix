# Production

`python -m replix.run_simulation` is the production pipeline: PDBs in, chunk files out. It is a caller of `rx.make_remd` / `rx.make_md` like any other (see [Usage](usage.md)), adding minimization, anneal starts, checkpoints and resume around them.

> The production dataset was generated with `sbatch/run_production.sh`, which wraps `run_simulation` with the production protocol. The flags below are documented in full by `python -m replix.run_simulation --help`.

## Pipeline

For each batch of sequences (one run per sequence and seed, all batched in one `make_remd`):

1. **Build**: `build_system` per sequence, padded to the largest with ghost atoms (`make_spec`, `--atom-multiple`).
2. **Minimize**: float64 L-BFGS with the constrained bonds held (`minimize_with_constraints`), optionally starting from a PPII backbone (`--start ppii`) and with the chains of a dimer pulled apart first (`--min-chain-separation-nm`). The result is checked (all-L, trans omega; `--allow-cis-pro` accepts a cis X-Pro) and written to `start.pdb`.
3. **Anneal** (optional, `--anneal`): every replica gets its own anneal, heated from the bottom rung to `--anneal-temp`, held, then cooled linearly to its own rung, with the production integrator and blow-up check. Each replica starts REMD from its last frame (`anneal_snapshot.pdb`).
4. **Warmup** (`--warmup-ns`): REMD on the warmup streams, recording nothing.
5. **Production**: `--frames-per-chunk` frames per `run` call, after which the chunk is written and the sampler checkpointed.

`--mode md` runs the same pipeline with one replica per run at `--temperature` through `make_md`.

## Usage

```bash
# REMD: three sequences in one batch, two seeds each
python -m replix.run_simulation --seq-file SEQUENCES.txt --seq-idx 0 1 2 --pdb-dir PDBS \
  --out-root ROOT --forcefield gb99dms --n-states 13 --min-temp 300 --max-temp 1000 --seeds 0 1 \
  --time-ns 25 --anneal

# MD: one replica per run at 300 K
python -m replix.run_simulation --mode md --temperature 300 --seq-file SEQUENCES.txt --seq-idx 0 1 2 \
  --pdb-dir PDBS --out-root ROOT --forcefield gb99dms --seeds 0 1 --steps-per-frame 250 --frames-per-chunk 1000
```

`--seq-file` holds one system per line (`Ace-Ala-Lys-Nme`, or two chains joined by `_` for a dimer), and `--pdb-dir` a flat directory of `<sequence>.pdb`.

?> `--n-states` takes one integer for every sequence or one per `--seq-idx`. Every sequence's replicas are topped up to the largest count with throwaway copies, so batch sequences of similar size and `n_states`.

### Resuming

Rerunning the same command continues from the last checkpoint, exactly, and exits at once if the runs have already reached `--time-ns`. Raising `--time-ns` extends the runs, giving the same result as having asked for the longer run in the first place.

!> A resume with different protocol settings (recorded in `run_settings.json`) is refused. `--start` and `--allow-cis-pro` only apply when a run starts, so they are not compared.

### Speed

The production configuration (`sbatch/validation_common.sh`'s `FAST`) uses every fused kernel:

```bash
--dtype mixed --pair-mode pallas --bonded pallas --constraint-kernel float32 \
  --constraint-sweeps 0 --constraint-tolerance 1e-6
```

`--frames-per-chunk` trades fewer returns to the host against more work lost to a killed job.

## Output

One directory per (sequence, seed) run, `<out-root>/data/remd/<run_name>` (`data/md` for MD; `<sequence>_seed<s>` with `--production-name`):

- `run_settings.json` — every argument, the rung count and ladder, and the replix commit.
- `temperatures.txt`, `swap_rates.txt` (cumulative, rewritten every chunk).
- `start.pdb` — the minimized structure; `anneal_snapshot.pdb` — the anneal starts, one model per rung.
- `checkpoint.npz` — the sampler state.
- `chunks/chunk_<first iteration>.npz`:
  - `iterations`, `states` (rung held by each replica), `potential` (kJ/mol), `accepted` / `proposed` (neighbour swaps);
  - `frame_iterations`, `positions` / `velocities` (n_frames, n_states, n_atoms, 3) float32, **demultiplexed by rung** (`--frame-states` keeps only the coldest; `--no-frame-velocities` drops velocities);
  - `nan_iterations` / `nan_states` / `nan_attempts` — every propagation attempt that came back NaN and was retried.

---

## Production Protocol

`sbatch/run_production.sh` runs batches allocated by `scripts/allocate_batches.py` as a Slurm array:

```bash
FF=gb99dms BATCH_DIR=/path/to/batches/gb99dms N_TASKS=80 sbatch --array=0-79 sbatch/run_production.sh
```

| Setting | Value |
|---|---|
| Ladder | Geometric, T_min triangular on 295-310 K (mode 300), T_max rising on 975-1000 K, drawn per sequence |
| Rungs | ceil(1.55 sqrt(atoms)), plus one with a small probability |
| Timestep | 4 fs at 300 K, tiers of 0.25 fs down to 2 fs above 948 K (dt ∝ sqrt(300 / T)) |
| Integrator | Langevin 1/ps, HBonds, HMR 3 Da, swaps every 125 steps |
| Dimers | COM restraint at 2.2-2.4 × (Rg_A + Rg_B) drawn per sequence, at least 2.5 nm, k = 1000 kJ/mol/nm² |
| Starts | PPII + rotamers, minimized, anneal 100 / 800 / 600 ps at 1000 K |
| Length | 12.5 ns up to 24 residues, else 25 ns; 250 frames per rung |

- `scripts/allocate_batches.py` — groups systems by force field, phase, run length and `n_states`, sorts them by padded atoms and cuts batches against a `n_systems × n_states × atoms²` budget. Writes `batch_XXXXX.txt` + `.json` sidecars.
- `scripts/build_production_pdbs.py` — builds missing PDBs for a batch with tleap (needs AmberTools).
- Finished batches leave a `.done` marker and are skipped on resubmit; failed ones leave `.failed`. Resubmitting a task continues the batch the time limit cut.

?> `scripts/convert_run_settings.py` converts run directories started with the old `run_remd` flags; a converted run resumes byte-identical.
