"""The checks that need no GPU and only the PDBs shipped in examples/: python checks/test_cpu.py [PDB_DIR]
(replix installed with the openmm extra, pip install -e ".[openmm]"; or PYTHONPATH=src). Run by ``make test`` and CI.

1. The package imports and builds both example systems (a capped monomer and a two-chain dimer with its COM restraint)
   for every force field.
2. Energies and forces of the padded batch equal OpenMM's (Reference platform), for both XLA pair implementations.
3. ``jax.grad`` of the energy equals minus the forces (to the rounding of two compiled graphs), in "float64" and
   "mixed" precision.
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

import replix as rx

PDBS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "examples"
NAMES = ["Ace-Ala-Nme", "Ace-Ala_Ace-Asp"]
failed = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        failed.append(name)


def openmm_energy_forces(system, x):
    import openmm
    from openmm import unit

    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(x * unit.nanometer)
    st = ctx.getState(getEnergy=True, getForces=True)
    return (
        st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
        st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
    )


for ff in rx.FORCEFIELDS:
    built = [rx.build_system(PDBS / f"{n}.pdb", ff, hydrogen_mass=3.0, com_restraint=True) for n in NAMES]
    params = [rx.SystemParams.from_openmm(system, topology) for system, topology, _ in built]
    check(f"{ff}: the dimer carries its COM restraint", params[0].com is None and params[1].com is not None)
    rng = np.random.default_rng(0)
    x0 = [x + 0.005 * rng.normal(size=x.shape) for _, _, x in built]  # off the PDB's idealized geometry
    reference = [openmm_energy_forces(system, x) for (system, _, _), x in zip(built, x0, strict=True)]
    systems = [rx.table_parts(p) for p in params]
    for pair_mode in ("dense", "unique"):
        spec = rx.make_spec(systems, "float64", pair_mode)
        tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))
        x = rx.pad_positions(x0, spec.n_atoms)
        e, f = (np.asarray(a) for a in rx.make_energy_and_force_fn(spec)(tables, x))
        err_e = max(abs(e[i] - eo) / max(1.0, abs(eo)) for i, (eo, _) in enumerate(reference))
        err_f = max(np.abs(f[i, : len(fo)] - fo).max() / np.abs(fo).max() for i, (_, fo) in enumerate(reference))
        check(f"{ff} {pair_mode}: energies vs OpenMM Reference", err_e < 1e-6, f"rel {err_e:.1e}")
        check(f"{ff} {pair_mode}: forces vs OpenMM Reference", err_f < 1e-5, f"rel {err_f:.1e}")
        check(f"{ff} {pair_mode}: no force on padding atoms", bool(np.all(f[0, params[0].n_atoms :] == 0)))
        for dtype in ("float64", "mixed"):
            spec_d = rx.make_spec(systems, dtype, pair_mode)
            tables_d = rx.pair_tables(spec_d, rx.make_atom_tables(spec_d, systems))
            energy, force = rx.make_energy_fn(spec_d), rx.make_force_fn(spec_d)
            grad = np.asarray(jax.grad(lambda y: energy(tables_d, y).sum())(jnp.asarray(x)))  # noqa: B023
            forces = np.asarray(force(tables_d, x))
            err = np.abs(grad + forces).max() / np.abs(forces).max()
            tolerance = 1e-12 if dtype == "float64" else 1e-5  # float32 force terms in "mixed"
            check(f"{ff} {pair_mode} {dtype}: jax.grad of the energy == -forces", err < tolerance, f"rel {err:.1e}")

print("\nALL PASSED" if not failed else f"\nFAILED: {failed}")
sys.exit(1 if failed else 0)
