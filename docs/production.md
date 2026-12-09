# Production

> These notes are still in development. `python -m replix.run_simulation --help` documents every flag.

`python -m replix.run_simulation` is the pipeline that generates the datasets: PDBs in, chunk files out. For each batch of sequences it builds and minimizes the systems, optionally anneals each replica to its rung (`--anneal`) and warms up (`--warmup-ns`), then runs REMD in chunks with a checkpoint after each. `--mode md` runs the same pipeline with one replica per run.

```bash
# REMD: both example systems in one batch, two seeds each
printf 'Ace-Ala-Nme\nAce-Ala_Ace-Asp\n' > sequences.txt
python -m replix.run_simulation --seq-file sequences.txt --seq-idx 0 1 --pdb-dir examples \
  --out-root ROOT --forcefield gb99dms --n-states 6 --min-temp 300 --max-temp 1000 --seeds 0 1 \
  --timestep-fs 4 --hydrogen-mass 3 --steps-per-swap 125 --swaps-per-frame 20 --time-ns 1 --com-restraint --anneal
```

`--seq-file` holds one system per line (two chains joined by `_` for a dimer), and `--pdb-dir` a flat directory of `<sequence>.pdb`.

Rerunning the same command resumes from the last checkpoint, exactly. Raising `--time-ns` extends the runs. A resume with different protocol settings is refused.

## Output

One directory per (sequence, seed) run, `<out-root>/data/remd/<sequence>_seed<s>` (`data/md` for MD):

- `run_settings.json` — every argument, the ladder, and the Replix commit.
- `temperatures.txt`, `swap_rates.txt`, `progress.tsv`.
- `start.pdb` — the minimized structure; `anneal_snapshot.pdb` — the anneal starts, one model per rung.
- `checkpoint.npz` — the sampler state.
- `chunks/chunk_<first iteration>.npz` — `positions` / `velocities` `(n_frames, n_states, n_atoms, 3)` float32, demultiplexed by rung, with `potential`, `states`, `accepted` / `proposed` and the NaN retries.

## Production protocol

`scripts/production/run_production.sh` runs one batch with the protocol the production dataset used:

```bash
scripts/production/run_production.sh BATCH.txt PDB_DIR OUT      # FF=gb99dms (default) or ff14sbonlysc; SEED=0
```

`BATCH.txt` holds one system per line, and `BATCH.json` next to it the batch's `n_states`, `time_ns` and `frame_interval`. Scheduling (Slurm arrays, retries) is left to the caller.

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

`scripts/production/allocate_batches.py` cuts a set of systems into batches, and `scripts/production/build_production_pdbs.py` builds missing PDBs with tleap (needs AmberTools).

This release runs the same protocol as the production dataset, but does not reproduce it bit for bit: the dataset was generated with a pre-release version and without deterministic GPU ops.
