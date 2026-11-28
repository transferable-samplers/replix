"""Checks of the per-atom parameter format: python checks/test_per_atom.py [PDB_DIR] (PYTHONPATH=src, CPU is enough)

1. ff14SB/OBC1 ("ff14sb-obc1"): energies and forces equal to OpenMM (Reference platform), monomer and dimer.
2. A dimer's parameters are its chains' parameters concatenated (indices offset): built from the two chains alone,
   in either order, they give the same energy and forces as the dimer itself (in that atom order), for every force
   field. This is what composing a system from per-chain parameters relies on.
"""

import sys
import tempfile
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

import replix as rx

PDBS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "examples"
MONOMER, DIMER = "Ace-Ala-Nme", "Ace-Ala_Ace-Asp"
INDEX_KEYS = {"bond_indices", "angle_indices", "torsion_indices", "exc_indices", "nb_exclusions"}
SHARED_KEYS = {"gb_neck_m0_table", "gb_neck_d0_table"}  # the force field's, not per atom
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


def replix_energy_forces(params, x):
    systems = [rx.table_parts(params)]
    spec = rx.make_spec(systems, "float64", atom_multiple=1)
    tables = rx.pair_tables(spec, rx.make_atom_tables(spec, systems))
    e, f = rx.make_energy_and_force_fn(spec)(tables, np.asarray(x)[None])
    return float(e[0]), np.asarray(f[0])


def chain_pdbs(path, tmp):
    """The two chains of a dimer PDB, each written as its own PDB."""
    from openmm import app

    pdb = app.PDBFile(str(path))
    out = []
    for keep in range(2):
        modeller = app.Modeller(pdb.topology, pdb.positions)
        modeller.delete([c for i, c in enumerate(pdb.topology.chains()) if i != keep])
        out.append(tmp / f"chain{keep}.pdb")
        with open(out[-1], "w") as f:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, f)
    return out


def concatenate(chains):
    """``SystemParams`` of ``chains`` (in that order) joined into one system: per-atom and per-term arrays
    concatenated, atom indices offset, the force field's constants and neck tables taken once (they must agree).
    """
    offsets = np.cumsum([0] + [c.n_atoms for c in chains[:-1]])
    ff = {"n_atoms": sum(c.n_atoms for c in chains)}
    for k, v in chains[0].ff.items():
        values = [c.ff[k] for c in chains]
        if k == "n_atoms":
            continue
        if v is None or np.ndim(v) == 0 or k in SHARED_KEYS:
            assert all(np.array_equal(w, v) for w in values), k
            ff[k] = v
        else:
            ff[k] = np.concatenate([w + o if k in INDEX_KEYS else w for w, o in zip(values, offsets, strict=True)])
    quads = [np.asarray(c.restraints[0]).reshape(-1, 4) + o for c, o in zip(chains, offsets, strict=True)]
    quads = np.concatenate(quads)
    restraints = (quads, *(np.concatenate([c.restraints[i] for c in chains]) for i in (1, 2, 3)))
    return rx.SystemParams(ff, restraints, None, np.concatenate([c.masses for c in chains]), None)


# ---------------------------------------------------------------------------------------------- 1. OBC1 vs OpenMM
for name in (MONOMER, DIMER):
    system, _, x0 = rx.build_system(PDBS / f"{name}.pdb", "ff14sb-obc1", constraints=None, com_restraint=True)
    params = rx.SystemParams.from_openmm(system)
    x = x0 + 0.005 * np.random.default_rng(0).normal(size=x0.shape)
    eo, fo = openmm_energy_forces(system, x)
    er, fr = replix_energy_forces(params, x)
    de, df = abs(er - eo) / max(1.0, abs(eo)), np.abs(fr - fo).max() / np.abs(fo).max()
    detail = f"E {er:.3f} dE rel {de:.1e} dF rel {df:.1e}"
    check(f"ff14sb-obc1 vs OpenMM Reference: {name}", de < 1e-6 and df < 1e-5, detail)

# ---------------------------------------------------------------------------------------------- 2. per-chain params
with tempfile.TemporaryDirectory() as tmp:
    paths = chain_pdbs(PDBS / f"{DIMER}.pdb", Path(tmp))
    for ff_name in ("ff14sb-obc1", "ff14sbonlysc", "gb99dms"):
        dimer_system, _, x0 = rx.build_system(PDBS / f"{DIMER}.pdb", ff_name, constraints=None)
        dimer = rx.SystemParams.from_openmm(dimer_system)
        chains = [rx.SystemParams.from_openmm(rx.build_system(p, ff_name, constraints=None)[0]) for p in paths]
        n0 = chains[0].n_atoms
        x = x0 + 0.005 * np.random.default_rng(1).normal(size=x0.shape)
        e, f = replix_energy_forces(dimer, x)
        for order in ((0, 1), (1, 0)):
            blocks = [np.arange(n0), np.arange(n0, len(x))]
            atoms = np.concatenate([blocks[i] for i in order])
            ec, fc = replix_energy_forces(concatenate([chains[i] for i in order]), x[atoms])
            de, df = abs(ec - e) / abs(e), np.abs(fc - f[atoms]).max() / np.abs(f).max()
            ok = de < 1e-12 and df < 1e-12
            check(f"{ff_name}: chains {order} concatenated == dimer", ok, f"dE {de:.1e} dF {df:.1e}")

print("\n" + ("all passed" if not failed else f"FAILED: {failed}"))
sys.exit(1 if failed else 0)
