r"""Production simulations with Replix, replica exchange (``--mode remd``, the default) or plain MD (``--mode md``).

REMD: minimize -> optional anneal -> warmup -> DEO REMD, with the runs of one or more sequences (one run per sequence
and seed) batched in one ``replix.make_remd``.

MD: the same pipeline with one replica per run at ``--temperature`` through ``replix.make_md``: minimize -> optional
anneal (cooled to the temperature) -> warmup -> Langevin MD, every run of every sequence and seed in one batch, with
the same integrator settings, chunks, checkpoints, resume, NaN retries and blow-up check. Runs go to
``<out_root>/data/md/``; a frame (with its potential energy) every ``--steps-per-frame`` steps, ``--frames-per-chunk``
of them per chunk file. In the files an "iteration" is a frame; a chunk's ``states`` are all 0 and its ``accepted`` /
``proposed`` empty.

In either mode: Several ``--seq-idx`` are padded to the largest sequence's atom count with ghost atoms
(``replix.make_spec``); every replica then costs as much as one of the largest and each sequence's replicas are
topped up to the largest sequence's count with throwaway copies, so batch sequences of similar size and n_states. Each
batch is also rounded up to a multiple of ``--atom-multiple`` (default 4) atoms, even for one sequence: the force
kernels ran 1.2-1.35x faster that way on an L40S. Each sequence keeps its own n_states (``--n-states``), ladder,
minimized structure and run directories.

Starting structures: every system is minimized once (float64, all systems through one compiled function of the padded
batch). By default every replica of every run starts from its sequence's minimized structure (``start.pdb``), and the
runs of different seeds differ only in their random streams: the hot rungs of the ladder decorrelate them.
``--anneal``: every replica gets its own anneal from the minimized structure (``replix.make_md``'s ``anneal``), heated
from the bottom rung to ``--anneal-temp`` over ``--anneal-heat-ps``, held there for ``--anneal-hold-ps``, then cooled
linearly to its own rung over ``--anneal-cool-ps`` (temperature updated every ``--anneal-update-ps``), with the
production integrator (collision rate, timestep tiers by the current temperature; lengths in --timestep-fs steps, as
production), NaN retries and blow-up check on every update. Each replica starts REMD from its last frame and
velocities (``anneal_snapshot.pdb``; ``start.pdb`` holds the minimized structure).

Resumable: every ``--frames-per-chunk`` frames (one call of the sampler, its loop on the device) the new records go to
``<run_dir>/chunks/`` and the sampler state to ``<run_dir>/checkpoint.npz``. Rerunning the same command continues from
there, exactly, and exits at once if the runs already reached ``--time-ns``; raising ``--time-ns`` extends them (the
same as having asked for the longer run).

Randomness: run (seed s) of ``sequence`` has the root key ``streams.run_key(s, sequence)``, and the anneal, warmup and
production draw from ``fold_in`` chains off it indexed by iteration (see replix.simulation.streams), so a run is the
same whether its seeds (or other sequences) are batched together or run one per job, resumes exactly with no stream
state to save, and a crash before the first checkpoint replays the same anneal and warmup.

One directory per (sequence, seed) run, ``<out_root>/data/remd/<sequence>_seed<s>`` (``data/md`` for MD):
    run_settings.json (every argument, the rung count and ladder, the COM restraint radius, the Replix commit; a
    resume with different protocol settings is refused),
    temperatures.txt, start.pdb (the minimized structure), with --anneal anneal_snapshot.pdb (the starting
    structures, one model per rung), swap_rates.txt (cumulative, rewritten every chunk), checkpoint.npz,
    progress.tsv (a line per chunk: time, iteration, speed),
    chunks/chunk_<first iteration>.npz:
        iterations (n_it,), states (n_it, n_replicas) state held by each replica, potential (n_it, n_replicas) kJ/mol,
        accepted / proposed (n_it, n_states - 1) neighbour swaps (i <-> i+1),
        frame_iterations (n_frames,), positions / velocities (n_frames, n_states, n_atoms, 3) float32, nm and nm/ps,
        demultiplexed by state (only the coldest --frame-states states if given; no velocities with
        --no-frame-velocities),
        nan_iterations / nan_states / nan_attempts (n_nan,): every propagation attempt that came back NaN and was
        retried with fresh noise, also counted in the log line of each chunk.

    python -m replix.run_simulation --seq-file SEQUENCES.txt --seq-idx 0 [1 ...] --pdb-dir DIR \
        --out-root ROOT --forcefield gb99dms --n-states 13 --min-temp 300 --max-temp 1000 --seeds 1 2 3 --anneal ...
    python -m replix.run_simulation --mode md --temperature 300 --seq-file SEQUENCES.txt --seq-idx 0 [1 ...] \
        --pdb-dir DIR --out-root ROOT --forcefield gb99dms --seeds 1 2 3 --steps-per-frame 250 ...
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax

jax.config.update("jax_enable_x64", True)  # "mixed" / "float64" state and the float64 minimizer

import jax.numpy as jnp
import numpy as np

import replix as rx
from replix.constants import PRECISIONS
from replix.simulation import ladders, streams
from replix.system import backbone, geometry, openmm_build

if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from replix.simulation.md import MD, MDState
    from replix.simulation.remd import REMD, REMDState


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--seq-file", required=True)
    p.add_argument(
        "--seq-idx",
        type=int,
        nargs="+",
        required=True,
        help="one or more indices into --seq-file; several sequences share one batch, padded to the largest",
    )
    p.add_argument("--pdb-dir", required=True, help="flat directory of <sequence>.pdb")
    p.add_argument("--out-root", required=True, help="runs go to <out-root>/data/<mode>/<sequence>_seed<s>")
    p.add_argument(
        "--mode",
        choices=["remd", "md"],
        default="remd",
        help="remd: replica exchange over a temperature ladder; md: one replica per run at --temperature",
    )
    p.add_argument("--temperature", type=float, default=None, help="K, --mode md")
    p.add_argument(
        "--n-states",
        nargs="+",
        default=None,
        help="--mode remd: rungs per ladder, one integer for every sequence or one integer per --seq-idx",
    )
    p.add_argument("--min-temp", type=float, default=300.0)
    p.add_argument("--max-temp", type=float, default=450.0)
    p.add_argument(
        "--temp-jitter",
        action="store_true",
        help="per-sequence jittered ladder (ladders.production_jitter_ladder): T_min triangular on "
        "[--min-temp, --jitter-min-temp-to] peaking at --jitter-min-temp-mode; T_max density rising "
        "linearly from --jitter-max-temp-lo to --max-temp",
    )
    p.add_argument("--jitter-min-temp-mode", type=float, default=300.0)
    p.add_argument("--jitter-min-temp-to", type=float, default=310.0)
    p.add_argument("--jitter-max-temp-lo", type=float, default=975.0)
    p.add_argument("--seeds", type=int, nargs="+", default=[0], help="one run per seed, batched together")
    p.add_argument("--time-ns", type=float, default=25.0, help="production length per replica")
    p.add_argument("--warmup-ns", type=float, default=0.5)
    p.add_argument("--timestep-fs", type=float, default=2.0)
    p.add_argument(
        "--hot-timestep-fs",
        type=float,
        nargs="+",
        default=None,
        help="per-rung timestep: rungs above --timestep-cutoff-k step with this instead of --timestep-fs "
        "(time and frame accounting stay in --timestep-fs steps); several values with as many cutoffs "
        "give tiers, e.g. --timestep-fs 4 --hot-timestep-fs 3 2 --timestep-cutoff-k 500 700",
    )
    p.add_argument("--timestep-cutoff-k", type=float, nargs="+", default=None, help="see --hot-timestep-fs")
    p.add_argument(
        "--steps-per-swap",
        type=int,
        default=None,
        help="remd: integration steps per iteration, between swap proposals (default 2500)",
    )
    p.add_argument(
        "--swaps-per-frame", type=int, default=None, help="remd: iterations between stored frames (default 1)"
    )
    p.add_argument(
        "--steps-per-frame",
        type=int,
        default=None,
        help="md: integration steps between stored frames, each with its potential energy (default 2500)",
    )
    p.add_argument(
        "--frames-per-chunk",
        type=int,
        default=10,
        help="frames per chunk: one sampler call (its loop and frame buffer on the device), then a chunk file "
        "and a checkpoint; larger: fewer returns to the host, more work lost to a killed job",
    )
    p.add_argument(
        "--frame-states",
        type=int,
        default=None,
        help="store frames (positions / velocities) of the coldest this many states only (default: all)",
    )
    p.add_argument(
        "--no-frame-velocities",
        dest="frame_velocities",
        action="store_false",
        help="record no velocity frames (checkpoints keep the velocities; halves frame memory and storage)",
    )
    p.add_argument("--forcefield", required=True, choices=list(rx.FORCEFIELDS))
    p.add_argument(
        "--implicit-solvent-kappa",
        type=float,
        default=None,
        help="Debye-Hueckel kappa (1/nm); default: the force field's (0.7)",
    )
    p.add_argument("--constraints", default="HBonds", help="HBonds or None")
    p.add_argument(
        "--hydrogen-mass",
        type=float,
        default=None,
        help="hydrogen mass repartitioning: hydrogen mass in daltons (e.g. 3 for 4 fs with HBonds)",
    )
    p.add_argument("--no-chirality-restraint", dest="chirality_restraint", action="store_false")
    p.add_argument("--no-omega-restraint", dest="omega_restraint", action="store_false")
    p.add_argument(
        "--com-restraint",
        action="store_true",
        help="two-chain systems: flat-bottom COM restraint between the chains "
        "(replix.system.openmm_build.add_com_restraint; no-op for one chain)",
    )
    p.add_argument(
        "--com-r0-nm",
        type=float,
        default=None,
        help="default: 2.3 x (Rg_A + Rg_B), Rg = 0.2 nm * n_residues^0.6 per chain, at least 2.5 nm "
        "(openmm_build.com_restraint_r0); "
        "the radius is recorded in run_settings.json and a resume with a different one is refused",
    )
    p.add_argument(
        "--com-r0-factor-jitter",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help="instead of the default factor 2.3: radius = f x (Rg_A + Rg_B), f uniform on [LO, HI] per "
        "sequence (jittered_com_r0_factor, stable-hash derived), still at least 2.5 nm; "
        "recorded as com_r0_nm",
    )
    p.add_argument("--com-k", type=float, default=1000.0, help="kJ/mol/nm^2")
    p.add_argument(
        "--min-chain-separation-nm",
        type=float,
        default=None,
        help="before and after minimizing, translate the last chain rigidly away (openmm_build.separate_chains) "
        "until no two atoms of different chains are closer than this",
    )
    p.add_argument(
        "--start",
        choices=["pdb", "ppii"],
        default="pdb",
        help="starting structure minimized: the PDB's positions, or backbone.production_start of them (PPII "
        "phi/psi, side-chain rotamers relieved), which avoids tleap's extended-chain overlaps that can jam "
        "minimization (a Pro-adjacent CA flattened, an omega pushed cis); only used when a run starts, "
        "so not compared on a resume",
    )
    p.add_argument(
        "--allow-cis-pro",
        action="store_true",
        help="the post-minimization geometry check accepts a cis X-Pro omega (unrestrained, so a valid "
        "state; the PDB itself must still be all-trans); only used when a run starts, so not compared "
        "on a resume",
    )
    p.add_argument("--dtype", default="mixed", choices=list(PRECISIONS))
    p.add_argument(
        "--no-rescale",
        dest="rescale",
        action="store_false",
        help="carry velocities over unscaled on accepted swaps, as openmmtools does",
    )
    p.add_argument("--anneal", action="store_true", help="per-replica anneal starts, see the docstring")
    p.add_argument("--anneal-temp", type=float, default=1000.0)
    p.add_argument("--anneal-heat-ps", type=float, default=100.0)
    p.add_argument("--anneal-hold-ps", type=float, default=300.0)
    p.add_argument("--anneal-cool-ps", type=float, default=600.0)
    p.add_argument("--anneal-update-ps", type=float, default=1.0)
    p.add_argument("--friction", type=float, default=1.0, help="Langevin collision rate, 1/ps")
    p.add_argument(
        "--atom-multiple",
        type=int,
        default=rx.ATOM_MULTIPLE,
        help="pad the batch with ghost atoms to a multiple of this many atoms (1: off); "
        "4 ran 1.2-1.35x faster on an L40S",
    )
    p.add_argument(
        "--constraint-sweeps",
        type=int,
        default=4,
        help="Jacobi SHAKE/RATTLE sweeps per solve; 0: iterate each solve to --constraint-tolerance, as OpenMM "
        "(which iterates to its tolerance: 1e-8 in openmmtools, ~1e-6 reached in CUDA single precision)",
    )
    p.add_argument(
        "--constraint-tolerance",
        type=float,
        default=None,
        help="relative tolerance for --constraint-sweeps 0 (default: 1e-8 with a float64 "
        "state); 1e-6 matches what OpenMM CUDA single precision reaches",
    )
    p.add_argument(
        "--constraint-kernel",
        default=None,
        choices=["float32", "float64"],
        help="SHAKE/RATTLE sweeps through the fused Pallas kernel (replix.kernels.constraints; GPU) with "
        "multipliers in this dtype: float64 is bit-identical to the XLA sweeps, float32 (bond vectors "
        "still differenced in float64) is ~2x cheaper with the same residuals; default: XLA",
    )
    p.add_argument(
        "--pair-mode",
        default="dense",
        choices=["dense", "unique", "pallas"],
        help="pair terms: dense XLA, unique-pair XLA, or the fused Pallas kernels (replix.kernels.nonbonded; GPU, "
        "float32 compute); with --bonded pallas, 1.36-1.55x faster steps on an L40S (8-mer to tetramer)",
    )
    p.add_argument(
        "--bonded",
        default="xla",
        choices=["xla", "pallas"],
        help="bonded terms through XLA or the fused Pallas kernel (replix.kernels.bonded; GPU, float32 compute); "
        "pallas: 9-25%% faster steps on an L40S (8-mer to tetramer batches), same forces to float32 rounding",
    )
    a = p.parse_args(argv)
    swap_flags = (a.steps_per_swap, a.swaps_per_frame)
    if a.mode == "md":
        if a.temperature is None or a.n_states is not None or a.temp_jitter:
            p.error("--mode md takes --temperature, and neither --n-states nor --temp-jitter")
        if any(f is not None for f in swap_flags):
            p.error("--mode md has no swaps: --steps-per-frame, not --steps-per-swap / --swaps-per-frame")
        # the REMD chunking with one frame per iteration (the names the rest of the pipeline and the files use)
        a.steps_per_swap, a.swaps_per_frame = a.steps_per_frame or 2500, 1
        a.n_states = ["1"]
    else:
        if a.temperature is not None or a.n_states is None:
            p.error("--mode remd takes --n-states (and --min-temp / --max-temp), not --temperature")
        if a.steps_per_frame is not None:
            p.error("--mode remd: --steps-per-swap and --swaps-per-frame, not --steps-per-frame")
        a.steps_per_swap = 2500 if a.steps_per_swap is None else a.steps_per_swap
        a.swaps_per_frame = 1 if a.swaps_per_frame is None else a.swaps_per_frame
    a.swaps_per_chunk = a.frames_per_chunk * a.swaps_per_frame  # iterations per sampler call / chunk file
    if len(a.n_states) not in (1, len(a.seq_idx)) or not all(
        n.isdigit() and int(n) > (0 if a.mode == "md" else 1) for n in a.n_states
    ):
        p.error("--n-states: one integer > 1, or one per --seq-idx")
    # one value for every sequence: a plain int
    a.n_states = int(a.n_states[0]) if len(a.n_states) == 1 else [int(n) for n in a.n_states]
    a.constraints = None if a.constraints in ("None", "none", "null") else a.constraints
    if (a.hot_timestep_fs is None) != (a.timestep_cutoff_k is None):
        p.error("--hot-timestep-fs and --timestep-cutoff-k go together")
    if a.hot_timestep_fs is not None:
        if len(a.hot_timestep_fs) != len(a.timestep_cutoff_k):
            p.error("one --hot-timestep-fs per --timestep-cutoff-k")
        if list(a.timestep_cutoff_k) != sorted(set(a.timestep_cutoff_k)):
            p.error("--timestep-cutoff-k must be strictly ascending")
    if a.com_r0_factor_jitter is not None and a.com_r0_nm is not None:
        p.error("--com-r0-factor-jitter and --com-r0-nm exclude each other")
    return a


def whole_iterations(time_ns: float, a: argparse.Namespace, flag: str) -> int:
    """``time_ns`` as a number of iterations (``--steps-per-swap`` steps of ``--timestep-fs`` each).

    Raises:
        ValueError: ``time_ns`` is not a whole number of iterations.
    """
    iterations = time_ns * 1e6 / (a.steps_per_swap * a.timestep_fs)
    n = round(iterations)
    if abs(iterations - n) > 1e-6:
        raise ValueError(
            f"{flag} {time_ns} ns is {iterations:.6f} iterations of {a.steps_per_swap} steps x {a.timestep_fs} fs: "
            "not a whole number"
        )
    return n


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Arguments that may differ on a resume (run length, chunking, paths, which runs are batched together); every other one
# is part of the protocol and must match the run's run_settings.json. n_states: the run's own rung count and ladder are
# compared instead (a per-sequence --n-states list depends on which runs are batched together). start: only shapes the
# structure a run starts from (a resume continues from its checkpoint), so runs started before --start existed, or with
# the other start, resume; likewise allow_cis_pro (the post-minimization check).
RESUMABLE_ARGS = {
    "time_ns",
    "swaps_per_chunk",
    "frames_per_chunk",
    "out_root",
    "pdb_dir",
    "seq_file",
    "seq_idx",
    "seeds",
    "n_states",
    "start",
    "allow_cis_pro",
}


def write_settings(
    batch: Batch, n_states: Sequence[int], com_r0: Sequence[float | None], a: argparse.Namespace
) -> None:
    """Write <run_dir>/run_settings.json (all arguments, the run's sequence, seed, rung count and ladder, COM restraint
    radius (None without one), the Replix commit), or, if it exists, raise when a protocol setting or the radius, rung
    count or ladder differs from it. ``n_states`` / ``com_r0``: per sequence.
    """
    try:
        commit = (
            subprocess.run(  # noqa: S603 (fixed arguments)
                ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],  # noqa: S607
                capture_output=True,
                text=True,
                timeout=10,
            ).stdout.strip()
            or None
        )
    except Exception:
        commit = None
    args = json.loads(json.dumps(vars(a), default=str))
    for d, (i, seed), lad in zip(batch.run_dirs, batch.runs, batch.ladders, strict=True):
        f = d / "run_settings.json"
        if f.exists():
            saved = json.loads(f.read_text())
            old = saved["args"]
            diff = {
                k: (old.get(k), args.get(k))
                for k in sorted(set(old) | set(args))
                if k not in RESUMABLE_ARGS and old.get(k) != args.get(k)
            }
            if diff:
                raise ValueError(f"{d}: settings differ from run_settings.json (was, now): {diff}")
            if saved["n_states"] != n_states[i] or not np.allclose(saved["temperatures"], lad, rtol=0, atol=1e-6):
                raise ValueError(
                    f"{d}: ladder differs from the run's (was {saved['n_states']} rungs "
                    f"{saved['temperatures']}, now {n_states[i]} rungs {[float(t) for t in lad]})"
                )
            was = saved["com_r0_nm"]
            if (was is None) != (com_r0[i] is None) or (was is not None and abs(was - com_r0[i]) > 1e-9):
                raise ValueError(f"{d}: COM restraint radius differs from the run's (was {was}, now {com_r0[i]} nm)")
            continue
        d.mkdir(parents=True, exist_ok=True)
        f.write_text(
            json.dumps(
                dict(
                    run_name=d.name,
                    sequence=batch.sequences[i],
                    seed=seed,
                    n_states=n_states[i],
                    temperatures=[float(t) for t in lad],
                    com_r0_nm=com_r0[i],
                    replix_commit=commit,
                    args=args,
                ),
                indent=1,
            )
        )


# ---------------------------------------------------------------------------------------------- the batch
@dataclass(frozen=True)
class Batch:
    """The systems of one invocation and their runs. Per sequence: ``topologies``, ``positions`` (the structures
    minimization starts from), ``params``, ``systems`` (their ``TableParts``); ``spec`` / ``tables``: the padded batch.
    Per run (one per sequence and seed, sequence-major): ``runs`` (sequence index, seed), ``run_dirs``, ``ladders``
    (K, ascending) and ``keys`` (root keys).
    """

    sequences: list[str]
    topologies: list[Any]
    positions: list[np.ndarray]
    params: list[rx.SystemParams]
    systems: list[rx.TableParts]
    spec: rx.BatchSpec
    tables: dict
    runs: list[tuple[int, int]]
    run_dirs: list[Path]
    ladders: list[np.ndarray]
    keys: list[jax.Array]

    @property
    def system_of_run(self) -> list[int]:
        return [i for i, _ in self.runs]


def jittered_com_r0_factor(sequence: str, lo: float, hi: float, seed: int = 0) -> float:
    """Per-sequence pseudorandom COM restraint factor (radius = factor x (Rg_A + Rg_B),
    ``openmm_build.com_restraint_r0``), uniform on [lo, hi], from the COM_RADIUS stream of ``run_key(seed, sequence)``
    (independent of the ladder and REMD streams, and shared by all seeds of the sequence).
    """
    key = streams.derive_key(streams.run_key(seed, sequence), streams.COM_RADIUS)
    return lo + (hi - lo) * float(jax.random.uniform(key, (), jnp.float32))


def build_batch(a: argparse.Namespace) -> Batch:
    """The sequences ``--seq-idx`` names as systems, tables, ladders and run directories (``run_settings.json``
    written, or checked on a resume).
    """
    all_sequences = Path(a.seq_file).read_text().split()
    for i in a.seq_idx:
        if not 0 <= i < len(all_sequences):
            raise ValueError(f"seq_idx {i} out of range for {len(all_sequences)} sequences in {a.seq_file}")
    sequences = [all_sequences[i] for i in a.seq_idx]
    if len(set(sequences)) < len(sequences):
        raise ValueError(f"--seq-idx {a.seq_idx} names a sequence twice")
    n_states = [a.n_states[k] if isinstance(a.n_states, list) else a.n_states for k in range(len(sequences))]
    runs = [(i, s) for i in range(len(sequences)) for s in a.seeds]  # one run per (sequence, seed), sequence-major
    run_dirs = [Path(a.out_root) / "data" / a.mode / f"{sequences[i]}_seed{s}" for i, s in runs]
    log(f"{sequences}, seeds {a.seeds} -> {[d.name for d in run_dirs]}; devices {jax.devices()}")

    com_factor = [
        openmm_build.COM_R0_FACTOR
        if a.com_r0_factor_jitter is None
        else jittered_com_r0_factor(seq, *a.com_r0_factor_jitter)
        for seq in sequences
    ]
    topologies, positions, params = [], [], []
    for seq, factor in zip(sequences, com_factor, strict=True):
        system, topology, x = rx.build_system(
            Path(a.pdb_dir) / f"{seq}.pdb",
            a.forcefield,
            implicit_solvent_kappa=a.implicit_solvent_kappa,
            constraints=a.constraints,
            hydrogen_mass=a.hydrogen_mass,
            chirality_restraint=a.chirality_restraint,
            omega_restraint=a.omega_restraint,
            com_restraint=a.com_restraint,
            com_r0_nm=a.com_r0_nm,
            com_k=a.com_k,
            com_r0_factor=factor,
        )
        topologies.append(topology)
        # after build_system's checks on the PDB itself; the minimizer starts from these positions
        positions.append(backbone.production_start(topology, x) if a.start == "ppii" else x)
        params.append(rx.SystemParams.from_openmm(system, topology))
    systems = [rx.table_parts(p) for p in params]
    spec = rx.make_spec(systems, a.dtype, a.pair_mode, a.bonded, a.constraint_kernel, atom_multiple=a.atom_multiple)
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))  # on the device, pair matrices formed once

    if a.mode == "md":
        ladder_of = [np.array([a.temperature]) for _ in sequences]
    elif a.temp_jitter:
        ladder_of = [
            ladders.production_jitter_ladder(
                seq, n, a.min_temp, a.jitter_min_temp_mode, a.jitter_min_temp_to, a.jitter_max_temp_lo, a.max_temp
            )
            for seq, n in zip(sequences, n_states, strict=True)
        ]
    else:
        ladder_of = [rx.geometric_temps(a.min_temp, a.max_temp, n) for n in n_states]
    com_r0 = [
        None
        if not a.com_restraint or len(list(t.chains())) != 2
        else a.com_r0_nm
        if a.com_r0_nm is not None
        else openmm_build.com_restraint_r0(t, factor)
        for t, factor in zip(topologies, com_factor, strict=True)
    ]
    batch = Batch(
        sequences=sequences,
        topologies=topologies,
        positions=positions,
        params=params,
        systems=systems,
        spec=spec,
        tables=tables,
        runs=runs,
        run_dirs=run_dirs,
        ladders=[ladder_of[i] for i, _ in runs],
        keys=[rx.run_key(s, sequences[i]) for i, s in runs],  # a run's streams depend only on (seed, sequence)
    )
    write_settings(batch, n_states, com_r0, a)

    hmr = "" if a.hydrogen_mass is None else f" (hydrogen mass {a.hydrogen_mass:g} Da)"
    for seq, p, lad in zip(sequences, params, ladder_of, strict=True):
        log(
            f"{seq}: {p.n_atoms} atoms{hmr}, {len(p.constraints[0]) if p.constraints else 0} constraints, "
            f"{len(a.seeds)} runs x {len(lad)} rungs at {', '.join(f'{t:.1f}' for t in lad)} K"
        )
    pad = f", padded to {spec.n_atoms} atoms" if spec.n_atoms > max(p.n_atoms for p in params) else ""
    log(f"{len(runs)} runs, {sum(map(len, batch.ladders))} rungs{pad}; dtype {a.dtype}")
    return batch


def integrator_settings(a: argparse.Namespace) -> dict[str, Any]:
    """The integrator keywords of ``make_md`` / ``make_remd``, shared by the anneal, the warmup and production."""
    return dict(
        timestep_fs=a.timestep_fs,
        friction=a.friction,
        hot_timestep_fs=None if a.hot_timestep_fs is None else tuple(a.hot_timestep_fs),
        timestep_cutoff_k=None if a.timestep_cutoff_k is None else tuple(a.timestep_cutoff_k),
        constraint_sweeps=a.constraint_sweeps or None,
        constraint_tolerance=a.constraint_tolerance,
    )


# ---------------------------------------------------------------------------------------------- starting structures
def separate_chains(batch: Batch, i: int, x: np.ndarray, when: str, a: argparse.Namespace) -> np.ndarray:
    """With --min-chain-separation-nm, system i's chains in ``x`` moved apart (``openmm_build.separate_chains``)."""
    if a.min_chain_separation_nm is None:
        return x
    x, shift = openmm_build.separate_chains(batch.topologies[i], x, a.min_chain_separation_nm)
    if shift:
        log(
            f"{batch.sequences[i]}: chains moved {shift * 10:.1f} A apart {when} minimizing, to "
            f"{a.min_chain_separation_nm * 10:g} A"
        )
    return x


def minimize(batch: Batch, a: argparse.Namespace) -> list[np.ndarray]:
    """Every system's structure minimized (float64, to openmmtools' 1 kJ/mol/nm; the batch padded as for the run, so
    one compiled function serves every system), then checked as ``build_system`` checks the PDB (all-L, all-trans
    omega). With --min-chain-separation-nm the chains are moved apart before minimizing, so the minimizer never
    relaxes around an inter-chain clash or ring spear, and again after, in case it pulled them back together.
    """
    t = time.perf_counter()
    spec = rx.make_spec(batch.systems, "float64", atom_multiple=a.atom_multiple)
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, batch.systems))
    x0 = [separate_chains(batch, i, x, "before", a) for i, x in enumerate(batch.positions)]
    minimized = rx.minimize_with_constraints(rx.make_energy_and_force_fn(spec), tables, batch.params, x0)
    for i, x in enumerate(minimized):
        openmm_build.validate_native_geometry(batch.topologies[i], x, allow_cis_pro=a.allow_cis_pro)
        minimized[i] = separate_chains(batch, i, x, "after", a)
    log(f"{len(minimized)} systems minimized in {time.perf_counter() - t:.1f} s")
    return minimized


def anneal_starts(
    batch: Batch, minimized: Sequence[np.ndarray], a: argparse.Namespace, integrator: dict[str, Any]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """--anneal: per run (structures, velocities), one per rung. Replica r of run k starts from its sequence's
    minimized structure annealed on its own trajectory (root key (ANNEAL, r) off the run's key): heated from the bottom
    rung of run 0 to ``--anneal-temp``, held, then cooled linearly to rung r, all trajectories in one ``make_md``.

    Raises:
        RuntimeError: a bond goes through a ring after minimization or the anneal.
        ValueError: a segment is not a whole number of temperature updates.
    """
    for i, x in enumerate(minimized):
        if spears := geometry.ring_spears(batch.topologies[i], x):
            raise RuntimeError(f"{batch.sequences[i]}: rings speared after minimizing: {spears}")
    x0, systems, keys = [], [], []
    for (i, _), ladder, run_key in zip(batch.runs, batch.ladders, batch.keys, strict=True):
        for r in range(len(ladder)):
            x0.append(minimized[i])
            systems.append(i)
            keys.append(np.asarray(streams.derive_key(run_key, streams.ANNEAL, r)))
    steps_per_ps = round(1000.0 / a.timestep_fs)
    update = max(1, round(a.anneal_update_ps * steps_per_ps))
    md = rx.make_md(batch.spec, n_steps=update, system_of_run=systems, **integrator)
    state = md.init(batch.tables, x0, batch.ladders[0][0], np.stack(keys))
    log(
        f"anneal, {len(keys)} trajectories: {batch.ladders[0][0]:.1f} -> {a.anneal_temp:g} K over "
        f"{a.anneal_heat_ps:g} ps, hold {a.anneal_hold_ps:g} ps, cool to each rung over {a.anneal_cool_ps:g} ps"
    )
    for segment, final in (("heat", a.anneal_temp), ("hold", a.anneal_temp), ("cool", np.concatenate(batch.ladders))):
        steps = round(getattr(a, f"anneal_{segment}_ps") * steps_per_ps)
        if steps % update:
            raise ValueError(f"anneal {segment} segment is not a multiple of --anneal-update-ps")
        t = time.perf_counter()
        state, records = md.anneal(batch.tables, state, final, steps, update)
        log(f"  {segment} done in {time.perf_counter() - t:.0f} s; NaN retries {len(records['nan_events'])}")
    x, v = np.asarray(state.positions), np.asarray(state.velocities)
    starts, velocities, first = [], [], 0
    for (i, _), ladder, d in zip(batch.runs, batch.ladders, batch.run_dirs, strict=True):
        rows, n_real = slice(first, first + len(ladder)), batch.params[i].n_atoms
        starts.append(x[rows, :n_real])
        velocities.append(v[rows, :n_real])
        first += len(ladder)
        for r, xr in enumerate(starts[-1]):
            if spears := geometry.ring_spears(batch.topologies[i], xr):
                raise RuntimeError(f"{d.name} rung {r}: rings speared after the anneal: {spears}")
    return starts, velocities


def write_models(path: Path, topology: Any, xs: np.ndarray) -> None:
    """``xs`` (n_models, n_atoms, 3) nm as the models of one PDB file."""
    from openmm import app, unit

    with open(path, "w") as f:
        app.PDBFile.writeHeader(topology, f)
        for r, x in enumerate(xs):
            app.PDBFile.writeModel(topology, x * unit.nanometer, f, modelIndex=r + 1)
        app.PDBFile.writeFooter(topology, f)


def starting_structures(
    batch: Batch, a: argparse.Namespace, integrator: dict[str, Any]
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Per run (structures, velocities), one per rung: the sequence's minimized structure at rest (``start.pdb``), or
    with --anneal each rung's annealed structure and velocities (``anneal_snapshot.pdb``).
    """
    minimized = minimize(batch, a)
    for (i, _), d in zip(batch.runs, batch.run_dirs, strict=True):
        write_models(d / "start.pdb", batch.topologies[i], minimized[i][None])
    if not a.anneal:
        starts = [
            np.repeat(minimized[i][None], len(lad), 0) for (i, _), lad in zip(batch.runs, batch.ladders, strict=True)
        ]
        return starts, [np.zeros_like(x) for x in starts]
    starts, velocities = anneal_starts(batch, minimized, a, integrator)
    for (i, _), d, xs in zip(batch.runs, batch.run_dirs, starts, strict=True):
        write_models(d / "anneal_snapshot.pdb", batch.topologies[i], xs)
    return starts, velocities


# ---------------------------------------------------------------------------------------------- storage
def _atomic_savez(path: Path, **arrays: ArrayLike) -> None:
    tmp = path.with_name(path.name[: -len(".npz")] + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


def _load_npz(path: Path) -> dict:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def append_progress(run_dirs: Sequence[Path], row: dict) -> None:
    """One line per chunk in every run's progress.tsv (header on creation): wall-clock time, job, host, device, the
    iteration reached, the chunk's simulation and total (with chunk / checkpoint writes) wall seconds, ns/day per
    replica and the batch's size. Each job's first chunk includes compilation, and a short last chunk recompiles.
    """
    for d in run_dirs:
        path = d / "progress.tsv"
        new = not path.exists()
        with open(path, "a") as f:
            if new:
                f.write("\t".join(row) + "\n")
            f.write("\t".join(str(v) for v in row.values()) + "\n")


def save_checkpoint(
    run_dir: Path,
    state: MDState | REMDState,
    rungs: ArrayLike,
    sl: slice,
    n_real: int,
    stats: dict,
) -> None:
    """One run's sampler state (its replicas ``sl`` of ``state``, ``n_real`` atoms); the previous checkpoint is kept as
    checkpoint_prev.npz, so a job killed between the runs' checkpoint writes can still resume every run from a common
    iteration. ``rungs``: the rung each replica of ``state`` holds.
    """
    data = dict(
        iteration=int(state.iteration),
        deo_odd_offset=bool(getattr(state, "odd", False)),  # MDState: no swaps
        positions=np.asarray(state.positions)[sl, :n_real],
        velocities=np.asarray(state.velocities)[sl, :n_real],
        replica_states=np.asarray(rungs)[sl].astype(np.int64),
        potential=np.asarray(state.potential, float)[sl],
        run_key=np.asarray(state.keys)[0],
        accepted_total=stats["accepted"],
        proposed_total=stats["proposed"],
    )
    tmp = run_dir / "checkpoint.tmp.npz"
    np.savez(tmp, **data)
    if (run_dir / "checkpoint.npz").exists():
        (run_dir / "checkpoint.npz").replace(run_dir / "checkpoint_prev.npz")
    tmp.replace(run_dir / "checkpoint.npz")


def load_checkpoints(run_dirs: Sequence[Path]) -> list[dict] | None:
    """Per run, the checkpoint at the latest iteration every run has (None if no run has one)."""
    avail = []
    for d in run_dirs:
        ck = {}
        for name in ("checkpoint.npz", "checkpoint_prev.npz"):
            if (d / name).exists():
                c = _load_npz(d / name)
                ck[int(c["iteration"])] = c
        avail.append(ck)
    if not any(avail):
        return None
    common = set.intersection(*(set(ck) for ck in avail))
    if not common:
        raise RuntimeError(
            "checkpoint iterations do not match across runs "
            f"({ {d.name: sorted(ck) for d, ck in zip(run_dirs, avail, strict=False)} }); "
            "the runs of one batch must be started and resumed together"
        )
    it = max(common)
    return [ck[it] for ck in avail]


def drop_chunks_after(run_dir: Path, iteration: int) -> None:
    """Delete chunk files written after the checkpoint being resumed from (or all, on a fresh start: iteration=-1), and
    any chunk_*.tmp.npz a killed job left mid-write (_atomic_savez).
    """
    for f in (run_dir / "chunks").glob("chunk_*.npz"):
        if f.name.endswith(".tmp.npz") or int(f.stem.split("_")[1]) > iteration:
            f.unlink()


def nan_summary(events: np.ndarray, ladders: Sequence[np.ndarray]) -> str:
    """'N (T K: n, ...)' for NaN events (phase, counter, run, replica, state, attempt); ``ladders``: per run."""
    if not len(events):
        return "0"
    temps, counts = np.unique([ladders[e[2]][e[4]] for e in events], return_counts=True)
    return f"{len(events)} (" + ", ".join(f"{t:.1f} K: {c}" for t, c in zip(temps, counts, strict=False)) + ")"


def write_chunks(
    run_dirs: Sequence[Path],
    slices: Sequence[slice],
    atom_counts: Sequence[int],
    records: dict[str, Any],
    last_iteration: int,
    stats: Sequence[dict[str, np.ndarray]],
    start: tuple[MDState | REMDState, np.ndarray] | None = None,
    frame_states: int | None = None,
) -> None:
    """Each run's part of ``records`` (``make_remd``'s, of the iterations ending at ``last_iteration``) as a chunk
    file, the frames (positions, and velocities if recorded) demultiplexed by state. ``start``: the state before the
    first iteration, written as iteration 0 (the first chunk of a run), with the rung each replica holds: (state,
    rungs). ``frame_states``: keep the frames of the coldest that many states only (None: all).
    """
    f32 = lambda a: np.asarray(a).astype(np.float32)
    start, start_rungs = start if start is not None else (None, None)
    for k, d in enumerate(run_dirs):
        sl, nr = slices[k], atom_counts[k]
        states, U = records["states"][:, sl].astype(np.int64), np.asarray(records["potential"], float)[:, sl]
        accepted, proposed = (np.asarray(records[key][k], np.int8) for key in ("accepted", "proposed"))
        frame_its = np.asarray(records["frame_iterations"], np.int64)
        frames = {key: records[key][:, sl, :nr] for key in ("positions", "velocities") if key in records}
        if start is not None:
            states = np.concatenate([np.asarray(start_rungs)[sl][None].astype(np.int64), states])
            U = np.concatenate([np.asarray(start.potential, float)[sl][None], U])
            accepted, proposed = (np.concatenate([np.zeros_like(a[:1]), a]) for a in (accepted, proposed))
            frame_its = np.concatenate([[0], frame_its])
            frames = {key: np.concatenate([f32(getattr(start, key))[sl, :nr][None], frames[key]]) for key in frames}
        first = last_iteration - len(states) + 1
        nan = np.array([(e[1], e[4], e[5]) for e in records["nan_events"] if e[2] == k], dtype=np.int64).reshape(-1, 3)
        # order[frame, state] = replica holding it
        order = np.argsort(states[frame_its - first], axis=1)[:, :frame_states]
        take = lambda arr: np.take_along_axis(arr, order[:, :, None, None], axis=1).astype(np.float32)  # noqa: B023
        _atomic_savez(
            d / "chunks" / f"chunk_{first:09d}.npz",
            iterations=np.arange(first, last_iteration + 1),
            states=states.astype(np.int16),
            potential=U,
            accepted=accepted,
            proposed=proposed,
            frame_iterations=frame_its,
            **{key: take(frame) for key, frame in frames.items()},
            nan_iterations=nan[:, 0],
            nan_states=nan[:, 1].astype(np.int16),
            nan_attempts=nan[:, 2].astype(np.int8),
        )
        stats[k]["accepted"] += accepted.sum(0)
        stats[k]["proposed"] += proposed.sum(0)
        np.savetxt(d / "swap_rates.txt", stats[k]["accepted"] / np.maximum(stats[k]["proposed"], 1))


# ---------------------------------------------------------------------------------------------- the two modes
def simulation(batch: Batch, a: argparse.Namespace, integrator: dict[str, Any]) -> tuple[MD | REMD, list[slice]]:
    """The sampler of the runs (``replix.make_md`` / ``make_remd``, a chunk of ``--frames-per-chunk`` frames per
    ``run``) and each run's replicas on the flat replica axis.
    """
    settings = dict(
        n_steps=a.swaps_per_chunk * a.steps_per_swap,
        system_of_run=batch.system_of_run,
        record_velocities=a.frame_velocities,
        **integrator,
    )
    if a.mode == "md":
        md = rx.make_md(batch.spec, steps_per_frame=a.steps_per_swap, **settings)
        return md, [slice(k, k + 1) for k in range(len(batch.runs))]
    remd = rx.make_remd(
        batch.spec,
        [len(lad) for lad in batch.ladders],
        steps_per_swap=a.steps_per_swap,
        steps_per_frame=a.steps_per_swap * a.swaps_per_frame,
        rescale_velocities_on_swap=a.rescale,
        **settings,
    )
    return remd, remd.layout_for(batch.tables).slices


def md_records(records: dict[str, Any]) -> dict[str, Any]:
    """``make_md``'s records (a frame per iteration) in ``make_remd``'s form, for the chunk files: every replica in
    rung 0, no swaps.
    """
    n, R = records["potential"].shape
    return dict(
        records,
        states=np.zeros((n, R), np.int16),
        accepted=[np.zeros((n, 0), np.int8)] * R,
        proposed=[np.zeros((n, 0), np.int8)] * R,
    )


def run_stage(
    sim: MD | REMD,
    batch: Batch,
    slices: Sequence[slice],
    n_swaps: int,
    warmup_swaps: int,
    a: argparse.Namespace,
    make_starts: Callable[[], tuple[list[np.ndarray], list[np.ndarray]]],
) -> None:
    """Run the runs of ``batch`` to ``n_swaps`` iterations with ``sim`` (``simulation``), resuming from their
    checkpoints if any; on a fresh start from ``make_starts()`` (per run (structures, velocities), one per rung), then
    ``warmup_swaps`` warmup iterations. Iteration 0 is the state after the warmup, with its potentials from an energy
    call of their own.
    """
    tables, run_dirs, run_ladders = batch.tables, batch.run_dirs, batch.ladders
    atom_counts = [batch.params[i].n_atoms for i in batch.system_of_run]
    keys = np.stack([np.asarray(k) for k in batch.keys])
    md = a.mode == "md"  # make_md: per run one structure (n_atoms, 3) and one temperature; no swaps, no rungs
    one = (lambda xs: [np.asarray(x)[0] for x in xs]) if md else (lambda xs: xs)
    rungs_of = (lambda state: np.zeros(len(run_dirs), np.int64)) if md else (lambda state: sim.rungs(state)[1])

    def new_stats(n: int, c: dict | None = None) -> dict[str, np.ndarray]:
        return (
            {"accepted": np.zeros(n - 1, np.int64), "proposed": np.zeros(n - 1, np.int64)}
            if c is None
            else {"accepted": np.array(c["accepted_total"]), "proposed": np.array(c["proposed_total"])}
        )

    ckpts = load_checkpoints(run_dirs)
    if ckpts is not None and int(ckpts[0]["iteration"]) >= n_swaps:
        log(f"runs already at iteration {int(ckpts[0]['iteration'])} >= {n_swaps}; nothing to do")
        return
    ns_per_iteration = a.steps_per_swap * a.timestep_fs / 1e6
    start = None
    if ckpts is None:
        log("starting from scratch")
        for d, lad in zip(run_dirs, run_ladders, strict=False):
            (d / "chunks").mkdir(parents=True, exist_ok=True)
            drop_chunks_after(d, -1)
            np.savetxt(d / "temperatures.txt", lad)
        starts, velocities = make_starts()
        state = sim.init(tables, one(starts), one(run_ladders), keys, velocities=one(velocities))
        if warmup_swaps:
            t = time.perf_counter()
            state, warm = sim.run(tables, state, warmup_swaps * a.steps_per_swap, warmup=True)
            log(
                f"warmup: {warmup_swaps} iterations ({a.warmup_ns} ns) in {time.perf_counter() - t:.0f} s; "
                f"NaN retries {nan_summary(warm['nan_events'], run_ladders)}"
            )
        U = sim.energies(tables, state)
        if not bool(jnp.all(jnp.isfinite(U))):
            raise rx.SimulationNaNError(f"NaN encountered in the energies of the starting state: {np.asarray(U)}")
        state = state._replace(potential=U)
        start = (state, rungs_of(state))
        stats = [new_stats(len(lad)) for lad in run_ladders]
    else:
        it = int(ckpts[0]["iteration"])
        log(f"resuming from iteration {it} ({it * ns_per_iteration:.2f} ns)")
        for c, d, key in zip(ckpts, run_dirs, keys, strict=False):
            drop_chunks_after(d, it)
            if not np.array_equal(c["run_key"], key):
                raise RuntimeError(f"{d}: checkpoint written with root key {c['run_key']}, this run's is {key}")
        held = [
            np.asarray(lad, float)[c["replica_states"]] for c, lad in zip(ckpts, run_ladders, strict=False)
        ]  # replica -> K
        state = sim.init(
            tables,
            one([c["positions"] for c in ckpts]),
            one(held),
            keys,
            velocities=one([c["velocities"] for c in ckpts]),
        )
        state = state._replace(
            potential=jnp.asarray(np.concatenate([c["potential"] for c in ckpts])),
            iteration=it,
            **({} if md else dict(odd=jnp.bool_(bool(ckpts[0]["deo_odd_offset"])))),
        )
        stats = [new_stats(len(lad), c) for lad, c in zip(run_ladders, ckpts, strict=False)]

    job = os.environ.get("SLURM_JOB_ID", "")
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        job = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}"
    device = jax.devices()[0].device_kind.replace(" ", "_")
    n_replicas = sum(map(len, run_ladders))
    while int(state.iteration) < n_swaps:
        it0, t = int(state.iteration), time.perf_counter()
        state, records = sim.run(tables, state, min(a.swaps_per_chunk, n_swaps - it0) * a.steps_per_swap)
        t_sim = time.perf_counter() - t
        it1 = int(state.iteration)
        if md:
            records = md_records(records)
        write_chunks(run_dirs, slices, atom_counts, records, it1, stats, start, a.frame_states)
        start = None
        rungs = rungs_of(state)
        for k, d in enumerate(run_dirs):
            save_checkpoint(d, state._replace(keys=keys[k : k + 1]), rungs, slices[k], atom_counts[k], stats[k])
        dt = time.perf_counter() - t
        append_progress(
            run_dirs,
            dict(
                time=time.strftime("%Y-%m-%dT%H:%M:%S"),
                job=job,
                host=socket.gethostname(),
                device=device,
                iteration=it1,
                ns=f"{it1 * ns_per_iteration:.3f}",
                chunk_iterations=it1 - it0,
                sim_s=f"{t_sim:.2f}",
                chunk_s=f"{dt:.2f}",
                ns_per_day_replica=f"{(it1 - it0) * ns_per_iteration / dt * 86400:.1f}",
                batch_runs=len(run_dirs),
                batch_replicas=n_replicas,
                batch_atoms=batch.spec.n_atoms,
            ),
        )
        rates = " | ".join(" ".join(f"{r:.2f}" for r in s["accepted"] / np.maximum(s["proposed"], 1)) for s in stats)
        log(
            f"iteration {it1}/{n_swaps} ({it1 * ns_per_iteration:.1f} ns): "
            f"{(it1 - it0) * ns_per_iteration / dt * 86400:.0f} ns/day per replica; "
            + ("" if md else f"swap rates {rates}; ")
            + f"NaN retries {nan_summary(records['nan_events'], run_ladders)}"
        )


# ---------------------------------------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> None:
    a = parse_args(argv)
    batch = build_batch(a)
    integrator = integrator_settings(a)
    n_swaps = whole_iterations(a.time_ns, a, "--time-ns")
    warmup_swaps = whole_iterations(a.warmup_ns, a, "--warmup-ns")
    step = f"{a.timestep_fs} fs" + (
        ""
        if a.hot_timestep_fs is None
        else " ("
        + ", ".join(f"{h:g} fs above {c:g} K" for h, c in zip(a.hot_timestep_fs, a.timestep_cutoff_k, strict=False))
        + ")"
    )
    log(
        f"{step}, swaps every {a.steps_per_swap} steps, {n_swaps} iterations ({a.time_ns} ns), "
        f"frames every {a.swaps_per_frame} iterations, chunks of {a.swaps_per_chunk} iterations"
    )
    sim, slices = simulation(batch, a, integrator)
    run_stage(sim, batch, slices, n_swaps, warmup_swaps, a, lambda: starting_structures(batch, a, integrator))
    log("done")


if __name__ == "__main__":
    main()
