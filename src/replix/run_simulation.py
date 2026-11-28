r"""Production simulations with replix, replica exchange (``--mode remd``, the default) or plain MD (``--mode md``).

REMD: the protocol of md-runner's ``src/generate_remd.py`` (minimize -> optional anneal -> warmup -> DEO REMD), with
the runs of one or more sequences (one run per sequence and seed) batched in one ``replix.make_remd``.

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
kernels ran 1.2-1.35x faster that way on an L40S. Each
sequence keeps its own n_states (``--n-states``), ladder, minimized structure and run directories.

Starting structures: by default every replica of every run starts from the sequence's minimized PDB structure
(``start.pdb``), and the runs of different seeds differ only in their random streams: the hot rungs of the ladder
decorrelate them. ``--anneal``: every replica gets its own anneal from the minimized structure, heated from
the bottom rung to ``--anneal-temp`` over ``--anneal-heat-ps``, held there for ``--anneal-hold-ps``, then cooled
linearly to its own rung over ``--anneal-cool-ps`` (temperature updated every ``--anneal-update-ps``), with the
production integrator (collision rate, timestep tiers by the current temperature; lengths in --timestep-fs steps, as
production) and the production blow-up check after every update. Each replica starts REMD from its last frame and
velocities (``anneal_snapshot.pdb``; ``start.pdb`` holds the minimized structure).

Resumable: every ``--frames-per-chunk`` frames (one call of the sampler, its loop on the device) the new records go to
``<run_dir>/chunks/`` and the sampler state to
``<run_dir>/checkpoint.npz``. Rerunning the same command continues from there, exactly, and exits at once if the
runs already reached ``--time-ns``; raising ``--time-ns`` extends them (the same as having asked for the longer run).

Randomness: run (seed s) of ``sequence`` has the root key ``rx.run_key(s, sequence)``, and the anneal,
warmup and production draw from ``fold_in`` chains off it indexed by iteration (see replix.simulation.streams), so a run
is
the same whether its seeds (or other sequences) are batched together or run one per job, resumes exactly with no stream
state to save, and a crash before the first checkpoint replays the same anneal and warmup.

One directory per (sequence, seed) run, ``<out_root>/data/remd/<run_name>`` (``data/md`` for MD) with generate_remd's
run naming:
    run_settings.json (every argument, the rung count and ladder, the replix commit; a resume with different protocol
    settings is refused; with --production-name the directory is just <sequence>_seed<s>),
    temperatures.txt, start.pdb (the minimized structure), with --anneal anneal_snapshot.pdb (the starting
    structures, one model per rung), swap_rates.txt (cumulative, rewritten every chunk), checkpoint.npz
    chunks/chunk_<first iteration>.npz:
        iterations (n_it,), states (n_it, n_replicas) state held by each replica, potential (n_it, n_replicas) kJ/mol,
        accepted / proposed (n_it, n_states - 1) neighbour swaps (i <-> i+1),
        frame_iterations (n_frames,), positions / velocities (n_frames, n_states, n_atoms, 3) float32, nm and nm/ps,
        demultiplexed by state (only the coldest --frame-states states if given; no velocities with
        --no-frame-velocities),
        nan_iterations / nan_states / nan_attempts (n_nan,): every propagation attempt that came back NaN and was
        retried with fresh noise, also counted in the log line of each chunk.

    $JX -m replix.run_simulation --seq-file SEQUENCES.txt --seq-idx 0 [1 ...] --pdb-dir DIR \
        --out-root ROOT --n-states 13 --min-temp 310 --max-temp 1000 --seeds 1 2 3 --anneal ...
    $JX -m replix.run_simulation --mode md --temperature 300 --seq-file SEQUENCES.txt --seq-idx 0 [1 ...] \
        --pdb-dir DIR --out-root ROOT --seeds 1 2 3 --steps-per-frame 250 --frames-per-chunk 1000 ...
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import socket
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax

jax.config.update("jax_enable_x64", True)  # "mixed" / "float64" state and the float64 minimizer

import jax.numpy as jnp
import numpy as np

import replix as rx
from replix.simulation import streams
from replix.system import build
from replix.system.batch import KB, PRECISIONS

if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from replix.simulation.dynamics import Propagator
    from replix.simulation.md import MD, MDState
    from replix.simulation.remd import REMD, REMDState
    from replix.system.batch import BatchSpec

FRICTION = 0.3  # 1/ps without --friction (hard-coded in generate_remd.py's LangevinDynamicsMove)
# A replica that comes back from a swap interval finite but with a distance constraint off by more than this (relative)
# has blown up without overflowing: fatal at once, never retried. Healthy states sit at the constraint tolerance.
MAX_VIOLATION = 1e-2
N_RESTART_ATTEMPTS = 4  # NaN recovery attempts per propagation, as in openmmtools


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
    p.add_argument("--out-root", required=True, help="runs go to <out-root>/data/remd/<run_name>")
    p.add_argument(
        "--production-name",
        action="store_true",
        help="name run directories <sequence>_seed<s> instead of encoding the settings; every run directory "
        "gets run_settings.json, and a resume with different protocol settings is refused",
    )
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
        help="leave velocities out of the chunks' frames (checkpoints keep them; halves frame storage)",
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
        help="two-chain systems: flat-bottom COM restraint between the chains (replix.build.add_com_restraint; "
        "no-op for one chain)",
    )
    p.add_argument(
        "--com-r0-nm",
        type=float,
        default=None,
        help="default: 2.3 x (Rg_A + Rg_B), Rg = 0.2 nm * n_residues^0.6 per chain, at least 2.5 nm "
        "(build.com_restraint_r0); "
        "the radius is recorded in run_settings.json and a resume with a different one is refused",
    )
    p.add_argument(
        "--com-r0-factor-jitter",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help="instead of the default factor 2.3: radius = f x (Rg_A + Rg_B), f uniform on [LO, HI] per "
        "sequence (ladders.jittered_com_r0_factor, stable-hash derived), still at least 2.5 nm; "
        "recorded as com_r0_nm",
    )
    p.add_argument("--com-k", type=float, default=1000.0, help="kJ/mol/nm^2")
    p.add_argument(
        "--min-chain-separation-nm",
        type=float,
        default=None,
        help="before and after minimizing, translate the last chain rigidly away (build.separate_chains) until no two "
        "atoms of different chains are closer than this",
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
    p.add_argument("--friction", type=float, default=None, help="Langevin collision rate, 1/ps; default: 0.3")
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
        help="SHAKE/RATTLE sweeps through the fused Pallas kernel (replix.constraints; GPU) with "
        "multipliers in this dtype: float64 is bit-identical to the XLA sweeps, float32 (bond vectors "
        "still differenced in float64) is ~2x cheaper with the same residuals; default: XLA",
    )
    p.add_argument(
        "--pair-mode",
        default="dense",
        choices=["dense", "unique", "pallas"],
        help="pair terms: dense XLA, unique-pair XLA, or the fused Pallas kernels (replix.nonbonded; GPU, "
        "float32 compute); with --bonded pallas, 1.36-1.55x faster steps on an L40S (8-mer to tetramer)",
    )
    p.add_argument(
        "--bonded",
        default="xla",
        choices=["xla", "pallas"],
        help="bonded terms through XLA or the fused Pallas kernel (replix.bonded; GPU, float32 compute); "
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
    # one value for every sequence: stored as a plain int, as before (run_settings.json resume check)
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


def run_name(sequence: str, a: argparse.Namespace, n_states: int, seed: int) -> str:
    """generate_remd's run directory name (plus _jit / _comjit tags for the jitter options), or with --production-name
    just <sequence>_seed<s> (the settings are in the directory's run_settings.json).
    """
    if a.production_name:
        return f"{sequence}_seed{seed}"
    frame_steps = a.steps_per_swap * a.swaps_per_frame  # steps between frames
    if a.mode == "md":
        name = f"{sequence}_md{a.temperature:g}K_{a.timestep_fs}_{frame_steps}"
    else:
        name = f"{sequence}_{int(a.min_temp)}K-{int(a.max_temp)}K_{n_states}_{a.timestep_fs}_{frame_steps}"
    if a.temp_jitter:  # _jit300-310-975: T_min mode, T_min upper end, T_max lower end
        name += f"_jit{a.jitter_min_temp_mode:g}-{a.jitter_min_temp_to:g}-{a.jitter_max_temp_lo:g}"
    if a.swaps_per_frame != 1:
        name += f"_swap{a.steps_per_swap}"
    if a.hot_timestep_fs is not None:  # one tier: _hot3above700K as before; several: _hot3above500K_2above700K
        name += "_hot" + "_".join(
            f"{h:g}above{c:g}K" for h, c in zip(a.hot_timestep_fs, a.timestep_cutoff_k, strict=False)
        )
    if a.hydrogen_mass is not None:
        name += f"_hmr{a.hydrogen_mass:g}"
    name += f"_{a.forcefield}"
    if a.implicit_solvent_kappa is not None:
        name += f"_kappa{a.implicit_solvent_kappa:g}"
    if a.friction is not None:
        name += f"_gamma{a.friction:g}"
    if a.com_restraint and "_" in sequence:  # two chains (A_B)
        name += "_com" + ("" if a.com_r0_nm is None else f"{a.com_r0_nm:g}nm")
        if a.com_r0_factor_jitter is not None:
            name += "jit{:g}-{:g}".format(*a.com_r0_factor_jitter)
    name += f"_anneal{seed}" if a.anneal else f"_seed{seed}"
    return name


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
# A run directory written by the old replix.run_remd (other argument names) is refused here; rewrite its
# run_settings.json with scripts/convert_run_settings.py to resume it.


def write_settings(
    run_dirs: Sequence[Path],
    runs: Sequence[tuple[int, int]],
    sequences: Sequence[str],
    n_states: dict[str, int],
    run_ladders: Sequence[np.ndarray],
    a: argparse.Namespace,
    com_r0: Sequence[float | None],
    legacy_com_r0: Sequence[float | None],
) -> None:
    """Write <run_dir>/run_settings.json (all arguments, the run's sequence, seed, rung count and ladder, COM restraint
    radius ``com_r0[i]`` (None without one), the replix commit), or, if it exists, raise when a protocol setting or the
    radius, rung count or ladder differs from it. Files from before the radius was recorded ran with --com-r0-nm if
    given, else
    ``legacy_com_r0[i]`` (build.legacy_com_restraint_r0, the default until 2026-10-29).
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
    for d, (i, seed), lad in zip(run_dirs, runs, run_ladders, strict=False):
        f = d / "run_settings.json"
        if f.exists():
            old = json.loads(f.read_text())["args"]
            diff = {
                k: (old[k], args.get(k))
                for k in old  # arguments added to run_simulation later are not compared
                if k not in RESUMABLE_ARGS and old[k] != args.get(k)
            }
            if diff:
                raise ValueError(f"{d}: settings differ from run_settings.json (was, now): {diff}")
            saved = json.loads(f.read_text())
            if saved["n_states"] != n_states[sequences[i]] or not np.allclose(
                saved["temperatures"], lad, rtol=0, atol=1e-6
            ):
                raise ValueError(
                    f"{d}: ladder differs from the run's (was {saved['n_states']} rungs "
                    f"{saved['temperatures']}, now {n_states[sequences[i]]} rungs {[float(t) for t in lad]})"
                )
            if "com_r0_nm" in saved:
                was = saved["com_r0_nm"]
            elif old.get("com_restraint"):
                was = old["com_r0_nm"] if old.get("com_r0_nm") is not None else legacy_com_r0[i]
            else:
                was = None
            if (was is None) != (com_r0[i] is None) or (was is not None and abs(was - com_r0[i]) > 1e-9):
                raise ValueError(f"{d}: COM restraint radius differs from the run's (was {was}, now {com_r0[i]} nm)")
            continue
        d.mkdir(parents=True, exist_ok=True)
        f.write_text(
            json.dumps(
                dict(
                    run_name=d.name,
                    sequence=sequences[i],
                    seed=seed,
                    n_states=n_states[sequences[i]],
                    temperatures=[float(t) for t in lad],
                    com_r0_nm=com_r0[i],
                    replix_commit=commit,
                    args=args,
                ),
                indent=1,
            )
        )


# ---------------------------------------------------------------------------------------------- anneal
def anneal(
    spec: BatchSpec,
    tables: dict,
    system_index: Sequence[int],
    x0: Sequence[np.ndarray],
    start_temp: float,
    target_temps: ArrayLike,
    keys: np.ndarray,
    a: argparse.Namespace,
    integrator: dict[str, Any],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """--anneal: one trajectory per starting structure, all in one batch (streams as ``hot_trajectories``), heated
    start_temp ->
    ``--anneal-temp``, held, then cooled linearly to ``target_temps[k]`` (see the docstring), with the production
    integrator (``integrator``: the builders' settings) and blow-up check. Returns (frames, velocities), unpadded.
    """
    steps_per_ps = int(round(1000.0 / a.timestep_fs))
    update = max(1, int(round(a.anneal_update_ps * steps_per_ps)))
    prop = rx.make_propagator(spec, **integrator)
    n = {}
    for seg in ("heat", "hold", "cool"):
        steps = int(round(getattr(a, f"anneal_{seg}_ps") * steps_per_ps))
        if steps % update:
            raise ValueError(f"anneal {seg} segment is not a multiple of --anneal-update-ps")
        n[seg] = steps // update
    high, target = a.anneal_temp, np.asarray(target_temps, float)
    heat = start_temp + np.arange(1, n["heat"] + 1) / n["heat"] * (high - start_temp)
    cool = high + np.arange(1, n["cool"] + 1)[:, None] / n["cool"] * (target[None] - high)
    temps = np.concatenate([np.repeat(np.r_[heat, np.full(n["hold"], high)][:, None], len(keys), 1), cool])

    log(
        f"anneal, {len(keys)} trajectories: {start_temp:.1f} -> {high:g} K over {a.anneal_heat_ps:g} ps, hold "
        f"{a.anneal_hold_ps:g} ps, cool to each rung over {a.anneal_cool_ps:g} ps"
    )
    return hot_trajectories(
        prop, tables, system_index, x0, start_temp, keys, temps, update, steps_per_ps, "anneal", MAX_VIOLATION
    )


def hot_trajectories(
    prop: Propagator,
    tables: dict,
    system_index: Sequence[int],
    x0: Sequence[np.ndarray],
    start_temp: float,
    keys: np.ndarray,
    temps: np.ndarray,
    update: int,
    steps_per_ps: int,
    label: str,
    max_violation: float | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Trajectory k (system ``system_index[k]`` of ``tables``) from ``x0[k]`` with the propagator ``prop``,
    velocities drawn at ``start_temp`` from (SCRAMBLE, 0) off keys[k], then ``update`` steps per call at
    ``temps[call, k]`` with noise from (SCRAMBLE, 1, call). With ``max_violation`` a trajectory ending a call with a
    relative constraint violation above it raises ``SimulationBlowUpError``. Returns (frames, velocities), unpadded.
    """
    K = len(keys)
    system_index = np.asarray(system_index, np.int32)
    n_real = np.asarray(tables["dyn"]["n_real"])
    x = rx.place_ghosts(jnp.asarray(rx.pad_positions(x0, prop.spec.n_atoms), prop.state_dtype), n_real[system_index])
    v = prop.velocities(
        tables,
        jnp.stack([streams.derive_key(r, streams.SCRAMBLE, 0) for r in keys]),
        np.full(K, start_temp),
        system_index,
    )
    call_keys = lambda call: jnp.stack([streams.derive_key(r, streams.SCRAMBLE, 1, call) for r in keys])
    check = max_violation is not None and prop.has_constraints

    t_start = time.perf_counter()
    for call, temp in enumerate(temps):
        x, v, _, viol = prop.run(
            tables,
            x,
            v,
            jnp.broadcast_to(jnp.asarray(temp, prop.state_dtype), (K,)),
            call_keys(call),
            system_index,
            update,
        )
        if check:
            viol = np.asarray(viol)
            if np.any(viol > max_violation):
                bad = np.flatnonzero(viol > max_violation)
                raise rx.SimulationBlowUpError(
                    f"{label}: trajectories {bad.tolist()} blew up at call {call} (T {temp[bad].round(1).tolist()} K; "
                    f"constraint violation {viol[bad].tolist()} > {max_violation:g})"
                )
        if (call + 1) % 1000 == 0:
            log(
                f"  {label} {(call + 1) * update / steps_per_ps:.0f} ps, T = {temp.min():.1f}-{temp.max():.1f} K "
                f"({time.perf_counter() - t_start:.0f} s)"
            )
    xf, vf = np.asarray(x), np.asarray(v)
    n_atoms = [int(n_real[system_index[k]]) for k in range(K)]
    frames = [xf[k, :n] for k, n in enumerate(n_atoms)]
    for k, xk in enumerate(frames):
        if not np.all(np.isfinite(xk)):
            raise rx.SimulationNaNError(f"NaN in {label} trajectory {k}")
    log(f"{label} done in {time.perf_counter() - t_start:.0f} s")
    return frames, [vf[k, :n] for k, n in enumerate(n_atoms)]


def anneal_starts(
    built: Sequence[tuple[Any, Any, np.ndarray]],
    spec: BatchSpec,
    tables: dict,
    system_of_run: Sequence[int],
    run_ladders: Sequence[np.ndarray],
    run_keys: Sequence[jax.Array],
    run_dirs: Sequence[Path],
    minimize: Callable[[int, np.ndarray], np.ndarray],
    a: argparse.Namespace,
    integrator: dict[str, Any],
    start_temp: float | None = None,
) -> tuple[tuple[list[np.ndarray], list[np.ndarray]], dict[int, np.ndarray]]:
    """--anneal: replica r of run k starts from its sequence's minimized PDB structure, annealed (to rung r) on its own
    trajectory (keys (SCRAMBLE, 3, r) off the run's key), from its last frame and velocities. Raises if a bond goes
    through a ring after minimization or the anneal. The trajectories start at ``start_temp`` (default: the bottom rung
    of run 0). Returns per run (structures, velocities), and the minimized structures (per system).
    """
    from .system import proline

    xmin, x0, traj_system, traj_keys = {}, [], [], []
    for k, i in enumerate(system_of_run):
        if i not in xmin:
            t = time.perf_counter()
            xmin[i] = minimize(i, built[i][2])
            if spears := proline.ring_spears(built[i][1], xmin[i]):
                raise RuntimeError(f"system {i}: rings speared after minimizing: {spears}")
            log(f"system {i} minimized in {time.perf_counter() - t:.1f} s")
        for r in range(len(run_ladders[k])):
            x0.append(xmin[i])
            traj_system.append(i)
            traj_keys.append(np.asarray(streams.derive_key(run_keys[k], streams.SCRAMBLE, 3, r)))
    start_temp = run_ladders[0][0] if start_temp is None else start_temp
    frames, vels = anneal(
        spec, tables, traj_system, x0, start_temp, np.concatenate(run_ladders), np.stack(traj_keys), a, integrator
    )
    starts, velocities, j = [], [], 0
    for k, i in enumerate(system_of_run):
        n = len(run_ladders[k])
        starts.append(np.stack(frames[j : j + n]))
        velocities.append(np.stack(vels[j : j + n]))
        j += n
        for r, x in enumerate(starts[-1]):
            if spears := proline.ring_spears(built[i][1], x):
                raise RuntimeError(f"{run_dirs[k].name} rung {r}: rings speared after the anneal: {spears}")
    return (starts, velocities), xmin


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
    betas: np.ndarray,
    stats: dict,
) -> None:
    """One run's sampler state (its replicas ``sl`` of ``state``, ``n_real`` atoms); the previous checkpoint is kept as
    checkpoint_prev.npz, so a job killed between the runs' checkpoint writes can still resume every run from a common
    iteration. ``rungs``: the rung each replica of ``state`` holds. energy_matrix: the reduced potentials
    u[replica, rung] = beta_rung U_replica.
    """
    U = np.asarray(state.potential, float)[sl]
    data = dict(
        iteration=int(state.iteration),
        deo_odd_offset=bool(getattr(state, "odd", False)),  # MDState: no swaps
        positions=np.asarray(state.positions)[sl, :n_real],
        velocities=np.asarray(state.velocities)[sl, :n_real],
        replica_states=np.asarray(rungs)[sl].astype(np.int64),
        energy_matrix=betas[None, :] * U[:, None],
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
    betas: Sequence[np.ndarray],
    records: dict[str, Any],
    last_iteration: int,
    stats: Sequence[dict[str, np.ndarray]],
    start: tuple[MDState | REMDState, np.ndarray] | None = None,
    frame_states: int | None = None,
    frame_velocities: bool = True,
) -> None:
    """Each run's part of ``records`` (``make_remd``'s, of the iterations ending at ``last_iteration``) as a chunk
    file, the frames demultiplexed by state. ``start``: the state before the first iteration, written as iteration 0
    (the first chunk of a run), with the rung each replica holds: (state, rungs). ``frame_states``: keep the frames of
    the coldest that many states only (None: all);
    ``frame_velocities``: store the frames' velocities too.
    """
    f32 = lambda a: np.asarray(a).astype(np.float32)
    start, start_rungs = start if start is not None else (None, None)
    for k, d in enumerate(run_dirs):
        sl, nr, b = slices[k], atom_counts[k], betas[k]
        states, U = records["states"][:, sl].astype(np.int64), np.asarray(records["potential"], float)[:, sl]
        accepted, proposed = (np.asarray(records[key][k], np.int8) for key in ("accepted", "proposed"))
        frame_its = np.asarray(records["frame_iterations"], np.int64)
        frames = {key: records[key][:, sl, :nr] for key in ("positions", "velocities")}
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
            # through the reduced potential of the lowest rung, as the checkpoint stores it (the files of earlier
            # runs hold exactly this)
            potential=(b[0] * U) / b[0],
            accepted=accepted,
            proposed=proposed,
            frame_iterations=frame_its,
            positions=take(frames["positions"]),
            **(dict(velocities=take(frames["velocities"])) if frame_velocities else {}),
            nan_iterations=nan[:, 0],
            nan_states=nan[:, 1].astype(np.int16),
            nan_attempts=nan[:, 2].astype(np.int8),
        )
        stats[k]["accepted"] += accepted.sum(0)
        stats[k]["proposed"] += proposed.sum(0)
        np.savetxt(d / "swap_rates.txt", stats[k]["accepted"] / np.maximum(stats[k]["proposed"], 1))


# ---------------------------------------------------------------------------------------------- the two modes
def simulation(
    spec: BatchSpec,
    tables: dict,
    system_of_run: Sequence[int],
    run_ladders: Sequence[np.ndarray],
    a: argparse.Namespace,
    integrator: dict[str, Any],
) -> tuple[MD | REMD, list[slice]]:
    """The sampler of the runs (``replix.make_md`` / ``make_remd``, a chunk of ``--frames-per-chunk`` frames per
    ``run``) and each run's replicas on the flat replica axis.
    """
    settings = dict(
        n_steps=a.swaps_per_chunk * a.steps_per_swap,
        system_of_run=system_of_run,
        n_restart_attempts=N_RESTART_ATTEMPTS,
        max_constraint_violation=MAX_VIOLATION,
        **integrator,
    )
    if a.mode == "md":
        return rx.make_md(spec, steps_per_frame=a.steps_per_swap, **settings), [
            slice(k, k + 1) for k in range(len(system_of_run))
        ]
    remd = rx.make_remd(
        spec,
        [len(lad) for lad in run_ladders],
        steps_per_swap=a.steps_per_swap,
        steps_per_frame=a.steps_per_swap * a.swaps_per_frame,
        rescale_velocities_on_swap=a.rescale,
        **settings,
    )
    return remd, remd.layout_for(tables)[0].slices


def md_records(records: dict[str, Any], it0: int, it1: int) -> dict[str, Any]:
    """``make_md``'s records of iterations it0 + 1 .. it1 (a frame each) in ``make_remd``'s form, for the chunk
    files: every replica in rung 0, no swaps.
    """
    n, R = it1 - it0, records["potential"].shape[1]
    return dict(
        records,
        states=np.zeros((n, R), np.int16),
        accepted=[np.zeros((n, 0), np.int8)] * R,
        proposed=[np.zeros((n, 0), np.int8)] * R,
        frame_iterations=np.arange(it0 + 1, it1 + 1),
    )


def run_stage(
    sim: MD | REMD,
    tables: dict,
    slices: Sequence[slice],
    atom_counts: Sequence[int],
    run_ladders: Sequence[np.ndarray],
    run_dirs: Sequence[Path],
    run_keys: Sequence[jax.Array],
    n_swaps: int,
    warmup_swaps: int,
    n_atoms: int,
    a: argparse.Namespace,
    make_starts: Callable[[], list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray]]],
) -> None:
    """Run the runs of ``run_dirs`` to ``n_swaps`` iterations with ``sim`` (``simulation``), resuming from their
    checkpoints if any; on a fresh start from ``make_starts()`` (per run, one structure per rung; or (structures,
    velocities), else velocities 0), then the warmup. Iteration 0 is the state after the warmup, with its potentials
    from an energy call of their own.
    """
    betas = [1.0 / (KB * np.asarray(lad, float)) for lad in run_ladders]
    keys = np.stack([np.asarray(k) for k in run_keys])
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
        starts = make_starts()
        starts, velocities = starts if isinstance(starts, tuple) else (starts, [np.zeros_like(x) for x in starts])
        state = sim.init(tables, one(starts), one(run_ladders), keys, velocities=one(velocities))
        t = time.perf_counter()
        state, warm = sim.warmup(tables, state, warmup_swaps * a.steps_per_swap)
        log(
            f"warmup: {warmup_swaps} iterations ({a.warmup_ns} ns) in {time.perf_counter() - t:.0f} s; "
            f"NaN retries {nan_summary(warm['nan_events'], run_ladders)}"
        )
        U = sim.energies(tables, state)
        if not bool(jnp.all(jnp.isfinite(U))):
            raise rx.SimulationNaNError(f"NaN encountered in the energies after the warmup: {np.asarray(U)}")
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
            potential=jnp.asarray(
                np.concatenate([c["energy_matrix"][:, 0] / b[0] for c, b in zip(ckpts, betas, strict=False)])
            ),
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
            records = md_records(records, it0, it1)
        write_chunks(
            run_dirs, slices, atom_counts, betas, records, it1, stats, start, a.frame_states, a.frame_velocities
        )
        start = None
        rungs = rungs_of(state)
        for k, d in enumerate(run_dirs):
            save_checkpoint(
                d, state._replace(keys=keys[k : k + 1]), rungs, slices[k], atom_counts[k], betas[k], stats[k]
            )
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
                batch_atoms=n_atoms,
            ),
        )
        rates = " | ".join(" ".join(f"{r:.2f}" for r in s["accepted"] / np.maximum(s["proposed"], 1)) for s in stats)
        log(
            f"iteration {it1}/{n_swaps} ({it1 * ns_per_iteration:.1f} ns): "
            f"{(it1 - it0) * ns_per_iteration / dt * 86400:.0f} ns/day per replica; "
            + ("" if a.mode == "md" else f"swap rates {rates}; ")
            + f"NaN retries {nan_summary(records['nan_events'], run_ladders)}"
        )


# ---------------------------------------------------------------------------------------------- main
def main(argv: Sequence[str] | None = None) -> None:
    a = parse_args(argv)
    all_sequences = Path(a.seq_file).read_text().split()
    for i in a.seq_idx:
        if not 0 <= i < len(all_sequences):
            raise ValueError(f"seq_idx {i} out of range for {len(all_sequences)} sequences in {a.seq_file}")
    sequences = [all_sequences[i] for i in a.seq_idx]
    if len(set(sequences)) < len(sequences):
        raise ValueError(f"--seq-idx {a.seq_idx} names a sequence twice")
    n_states = {seq: a.n_states[k] if isinstance(a.n_states, list) else a.n_states for k, seq in enumerate(sequences)}
    # one run per (sequence, seed), sequence-major
    runs = [(i, s) for i in range(len(sequences)) for s in a.seeds]
    run_dirs = [
        Path(a.out_root) / "data" / a.mode / run_name(sequences[i], a, n_states[sequences[i]], s) for i, s in runs
    ]
    log(f"{sequences}, seeds {a.seeds} -> {[d.name for d in run_dirs]}; devices {jax.devices()}")

    com_factor = {
        seq: build.COM_R0_FACTOR
        if a.com_r0_factor_jitter is None
        else rx.jittered_com_r0_factor(seq, *a.com_r0_factor_jitter)
        for seq in sequences
    }
    built = []
    for seq in sequences:
        pdb_path = Path(a.pdb_dir) / f"{seq}.pdb"
        built.append(
            rx.build_system(
                pdb_path,
                a.forcefield,
                a.implicit_solvent_kappa,
                constraints=a.constraints,
                hydrogen_mass=a.hydrogen_mass,
                chirality_restraint=a.chirality_restraint,
                omega_restraint=a.omega_restraint,
                com_restraint=a.com_restraint,
                com_r0_nm=a.com_r0_nm,
                com_k=a.com_k,
                com_r0_factor=com_factor[seq],
            )
        )
    if a.start == "ppii":  # after build_system's checks on the PDB itself; the minimizer starts from these positions
        from replix.system import backbone

        built = [(s, t, backbone.production_start(t, x)) for s, t, x in built]
    params = [rx.SystemParams.from_openmm(s, t) for s, t, _ in built]
    parts = [rx.table_parts(p) for p in params]
    spec = rx.make_spec(parts, a.dtype, a.pair_mode, a.bonded, a.constraint_kernel, atom_multiple=a.atom_multiple)
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, parts))  # on the device, pair matrices formed once
    if a.mode == "md":
        ladders = {seq: np.array([a.temperature]) for seq in sequences}
    elif a.temp_jitter:
        ladders = {
            seq: rx.production_jitter_ladder(
                seq,
                n_states[seq],
                a.min_temp,
                a.jitter_min_temp_mode,
                a.jitter_min_temp_to,
                a.jitter_max_temp_lo,
                a.max_temp,
            )
            for seq in sequences
        }
    else:
        ladders = {seq: rx.geometric_temps(a.min_temp, a.max_temp, n_states[seq]) for seq in sequences}
    run_ladders = [ladders[sequences[i]] for i, _ in runs]
    tops = [b[1] for b in built]
    com_r0 = [
        None
        if not a.com_restraint or len(list(t.chains())) != 2
        else a.com_r0_nm
        if a.com_r0_nm is not None
        else build.com_restraint_r0(t, com_factor[sequences[i]])
        for i, t in enumerate(tops)
    ]
    legacy_com_r0 = [build.legacy_com_restraint_r0(t) if len(list(t.chains())) == 2 else None for t in tops]
    write_settings(run_dirs, runs, sequences, n_states, run_ladders, a, com_r0, legacy_com_r0)
    system_of_run = [i for i, _ in runs]
    # the integrator's settings, shared by every builder call (anneal, warmup, production)
    integrator = dict(
        timestep_fs=a.timestep_fs,
        friction=FRICTION if a.friction is None else a.friction,
        hot_timestep_fs=None if a.hot_timestep_fs is None else tuple(a.hot_timestep_fs),
        timestep_cutoff_k=None if a.timestep_cutoff_k is None else tuple(a.timestep_cutoff_k),
        constraint_sweeps=a.constraint_sweeps or None,
        constraint_tolerance=a.constraint_tolerance,
    )
    n_swaps = whole_iterations(a.time_ns, a, "--time-ns")
    warmup_swaps = max(1, whole_iterations(a.warmup_ns, a, "--warmup-ns"))
    run_keys = [rx.run_key(s, sequences[i]) for i, s in runs]  # a run's streams depend only on (seed, sequence)
    K = len(runs)
    hmr = "" if a.hydrogen_mass is None else f" (hydrogen mass {a.hydrogen_mass:g} Da)"
    for seq, p in zip(sequences, params, strict=False):
        log(
            f"{seq}: {p.n_atoms} atoms{hmr}, {len(p.constraints[0]) if p.constraints else 0} constraints, "
            f"{len(a.seeds)} runs x {len(ladders[seq])} rungs at {', '.join(f'{t:.1f}' for t in ladders[seq])} K"
        )
    pad = (
        f", padded to {spec.n_atoms} atoms"
        if spec.n_atoms > max(p.n_atoms for p in params) or len(sequences) > 1
        else ""
    )
    step = f"{a.timestep_fs} fs" + (
        ""
        if a.hot_timestep_fs is None
        else " ("
        + ", ".join(f"{h:g} fs above {c:g} K" for h, c in zip(a.hot_timestep_fs, a.timestep_cutoff_k, strict=False))
        + ")"
    )
    log(
        f"{K} runs, {sum(map(len, run_ladders))} rungs{pad}; dtype {a.dtype}, {step}, swaps every "
        f"{a.steps_per_swap} steps, {n_swaps} iterations ({a.time_ns} ns), "
        f"frames every {a.swaps_per_frame} iterations"
    )

    # openmmtools' sampler.minimize tolerance, kJ/mol/nm
    tol = 1.0
    eg64 = functools.cache(lambda i: jax.jit(rx.make_energy(parts[i], "float64")))

    def separate(i: int, x: np.ndarray, when: str) -> np.ndarray:
        """With --min-chain-separation-nm, system i's chains in x moved apart (build.separate_chains)."""
        if a.min_chain_separation_nm is None:
            return x
        x, shift = build.separate_chains(built[i][1], x, a.min_chain_separation_nm)
        if shift:
            log(
                f"system {i}: chains moved {shift * 10:.1f} A apart {when} minimizing, to "
                f"{a.min_chain_separation_nm * 10:g} A"
            )
        return x

    def minimize(i: int, x0: np.ndarray) -> np.ndarray:
        """System i's structure x0 minimized, then checked as build_system checks the PDB (all-L, all-trans omega). With
        --min-chain-separation-nm its chains are moved apart (build.separate_chains) before minimizing, so the
        minimizer never relaxes around an inter-chain clash or ring spear, and again after, in case it pulled them
        back together.
        """
        x0 = separate(i, x0, "before")
        eg64_i, masses, constraints = eg64(i), params[i].masses, params[i].constraints
        if constraints is not None:
            inv_mass = np.where(masses > 0, 1.0 / np.where(masses > 0, masses, 1.0), 0.0)
            x = rx.minimize_with_constraints(x0, eg64_i, *constraints, inv_mass, tolerance=tol)
        else:
            fe64 = lambda x: (lambda e, g: (-np.asarray(g), float(e)))(*eg64_i(jnp.asarray(x)))
            x = rx.minimize_energy(x0, fe64, tolerance=tol)
        build.validate_native_geometry(built[i][1], x, allow_cis_pro=a.allow_cis_pro)
        return separate(i, x, "after")

    def write_models(path: Path, topology: Any, xs: np.ndarray) -> None:
        from openmm import app, unit

        with open(path, "w") as f:
            app.PDBFile.writeHeader(topology, f)
            for r, x in enumerate(xs):
                app.PDBFile.writeModel(topology, x * unit.nanometer, f, modelIndex=r + 1)
            app.PDBFile.writeFooter(topology, f)

    def initial_starts(
        dirs: Sequence[Path], lads: Sequence[np.ndarray], keys: Sequence[jax.Array]
    ) -> list[np.ndarray] | tuple[list[np.ndarray], list[np.ndarray]]:
        """Starting structures of the runs (ladders ``lads``, root keys ``keys``, files to ``dirs``): minimized, and
        with --anneal annealed (structures and velocities).
        """
        if a.anneal:
            (starts, vels), xmin = anneal_starts(
                built, spec, tables, system_of_run, lads, keys, dirs, minimize, a, integrator, run_ladders[0][0]
            )
            for d, xs, (i, _) in zip(dirs, starts, runs, strict=False):
                write_models(d / "start.pdb", built[i][1], xmin[i][None])
                write_models(d / "anneal_snapshot.pdb", built[i][1], xs)
            return starts, vels
        xmin = []
        for i, seq in enumerate(sequences):
            t = time.perf_counter()
            xmin.append(minimize(i, built[i][2]))
            log(f"{seq} minimized in {time.perf_counter() - t:.1f} s")
        for d, (i, _) in zip(dirs, runs, strict=False):
            write_models(d / "start.pdb", built[i][1], xmin[i][None])
        return [np.repeat(xmin[i][None], len(lad), 0) for (i, _), lad in zip(runs, lads, strict=False)]

    sim, slices = simulation(spec, tables, system_of_run, run_ladders, a, integrator)
    run_stage(
        sim,
        tables,
        slices,
        [params[i].n_atoms for i in system_of_run],
        run_ladders,
        run_dirs,
        run_keys,
        n_swaps,
        warmup_swaps,
        spec.n_atoms,
        a,
        lambda: initial_starts(run_dirs, run_ladders, run_keys),
    )
    log("done")


if __name__ == "__main__":
    main()
