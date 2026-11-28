"""Checks of tables composed from chains: python checks/test_compose.py [PDB_DIR] (PYTHONPATH=src, CPU is enough)

For every force field, a dimer's chains in either order (and a monomer alone), without and with HBonds constraints
(XLA and Pallas solver tables), padded to their own sizes and to larger ones, with and without the COM restraint, in
every precision and with either bonded kernel: ``join_table_parts`` of the chains' ``table_parts`` gives the spec
(``make_spec``) and tables (``make_atom_tables``) of the system concatenated whole (its torsions grouped over the whole
system), leaf for leaf and bit for bit. The COM restraint ``join_table_parts`` adds between two chains is the one
``build_system(com_restraint=True)`` gives the dimer (OpenMM element masses), bit for bit, with hydrogen mass
repartitioning too. Building tables (every kind, from ``SystemParams`` and from parts) gives numpy
arrays only and never starts a JAX backend: everything is on the host until ``pair_tables``."""

import subprocess
import sys
import tempfile
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np

import replix as rx

PDBS = Path(sys.argv[1] if len(sys.argv) > 1 else "/network/scratch/t/tanc/replix-validation/pdbs")
MONOMER, DIMER = "MAPQTIAT", "KRKKRKRKKRKR_EDEEDEDEEDED"
INDEX_KEYS = {"bond_indices", "angle_indices", "torsion_indices", "exc_indices", "nb_exclusions"}
SHARED_KEYS = {"gb_neck_m0_table", "gb_neck_d0_table"}
failed = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        failed.append(name)


def chain_params(path, forcefield, tmp, constraints, hydrogen_mass=None):
    """``SystemParams`` of each chain of a PDB alone (the force field's restraints)."""
    from openmm import app

    pdb = app.PDBFile(str(path))
    out = []
    for keep in range(pdb.topology.getNumChains()):
        modeller = app.Modeller(pdb.topology, pdb.positions)
        modeller.delete([c for i, c in enumerate(pdb.topology.chains()) if i != keep])
        p = tmp / f"chain{keep}.pdb"
        with open(p, "w") as f:
            app.PDBFile.writeFile(modeller.topology, modeller.positions, f)
        system, topology, _ = rx.build_system(p, forcefield, constraints=constraints, hydrogen_mass=hydrogen_mass)
        out.append(rx.SystemParams.from_openmm(system, topology))
    return out


def concatenate(chains, com):
    """The system of ``chains`` (in that order) as ``SystemParams``: arrays concatenated, atom indices offset."""
    offsets = np.cumsum([0] + [c.n_atoms for c in chains[:-1]])
    ff = {"n_atoms": sum(c.n_atoms for c in chains)}
    for k, v in chains[0].ff.items():
        values = [c.ff[k] for c in chains]
        if k == "n_atoms":
            continue
        if v is None or np.ndim(v) == 0 or k in SHARED_KEYS:
            ff[k] = v
        else:
            ff[k] = np.concatenate([w + o if k in INDEX_KEYS else w for w, o in zip(values, offsets, strict=True)])
    quads = [np.asarray(c.restraints[0]).reshape(-1, 4) + o for c, o in zip(chains, offsets, strict=True)]
    quads = np.concatenate(quads)
    restraints = (quads, *(np.concatenate([c.restraints[i] for c in chains]) for i in (1, 2, 3)))
    cons = None
    if chains[0].constraints is not None:
        pairs = np.concatenate([np.asarray(c.constraints[0]) + o for c, o in zip(chains, offsets, strict=True)])
        cons = (pairs, np.concatenate([c.constraints[1] for c in chains]))
    masses = np.concatenate([c.masses for c in chains])
    return rx.SystemParams(ff, restraints, com, masses, cons, np.concatenate([c.element_masses for c in chains]))


def com_of(chains, r0, k):
    masses = np.concatenate([c.element_masses for c in chains]).astype(float)  # build.add_com_restraint's weights
    first = np.arange(len(masses)) < chains[0].n_atoms
    wa, wb = (np.where(g, masses, 0.0) / masses[g].sum() for g in (first, ~first))
    return dict(wa=wa, wb=wb, r0=r0, k=k)


def same(a, b):
    la, lb = jax.tree_util.tree_flatten_with_path(a)[0], jax.tree_util.tree_flatten_with_path(b)[0]
    if [p for p, _ in la] != [p for p, _ in lb]:
        return False, "different keys"
    for (path, x), (_, y) in zip(la, lb, strict=True):
        x, y = np.asarray(x), np.asarray(y)
        if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y):
            return False, f"{jax.tree_util.keystr(path)} {x.dtype}{x.shape} vs {y.dtype}{y.shape}"
    return True, ""


with tempfile.TemporaryDirectory() as tmp:
    for ff_name in ("ff14sb-obc1", "ff14sbonlysc", "gb99dms"):
        for constraints in (None, "HBonds"):
            for name in (MONOMER, DIMER):
                chains = chain_params(PDBS / f"{name}.pdb", ff_name, Path(tmp), constraints)
                built = [rx.table_parts(c) for c in chains]
                orders = [(0,)] if len(chains) == 1 else [(0, 1), (1, 0)]
                for order in orders:
                    sizes = rx.system_sizes([rx.join_table_parts([built[i] for i in order])])
                    sizes = {k: v for k, v in sizes.items() if not k.startswith("slot_")}
                    bigger = {k: v + 3 for k, v in sizes.items()}
                    cases = [("float64", sizes, False, None, "xla"), ("float64", bigger, True, None, "xla")]
                    cases += [("mixed", bigger, True, None, "xla"), ("float32", sizes, False, None, "xla")]
                    cases += [("mixed", sizes, True, None, "pallas")]
                    if constraints:
                        cases += [("mixed", sizes, True, "float32", "pallas")]
                    for dtype, pad, com, ck, bonded in cases:
                        com = com and len(order) == 2
                        ordered = [chains[i] for i in order]
                        whole = concatenate(ordered, com_of(ordered, 1.5, 1000.0) if com else None)
                        joined = [rx.join_table_parts([built[i] for i in order], 1.5 if com else None, 1000.0)]
                        kw = dict(atom_multiple=1, n_atoms=pad["n_atoms"], sizes=pad, com=True)
                        spec = rx.make_spec(joined, dtype, bonded=bonded, constraint_kernel=ck, **kw)
                        spec_b = rx.make_spec([rx.table_parts(whole)], dtype, bonded=bonded, constraint_kernel=ck, **kw)
                        ok, detail = same(
                            rx.make_atom_tables(spec, joined), rx.make_atom_tables(spec_b, [rx.table_parts(whole)])
                        )
                        padded = "padded" if pad is bigger else "own sizes"
                        tag = f"{ff_name} {constraints} {name} {order} {dtype} {padded} {bonded} {ck}"
                        tag += " COM" if com else ""
                        check(f"spec joined == whole: {tag}", spec == spec_b, "" if spec == spec_b else str(spec))
                        check(f"tables joined == whole: {tag}", ok, detail)
    # the COM restraint of joined chains == build_system's of the dimer (element masses), with HMR too
    for ff_name in ("ff14sbonlysc", "gb99dms"):
        for hydrogen_mass in (None, 3.0):
            dimer = rx.SystemParams.from_pdb(
                PDBS / f"{DIMER}.pdb", ff_name, hydrogen_mass=hydrogen_mass, com_restraint=True, com_r0_nm=1.5
            )[0]
            parts = [
                rx.table_parts(c) for c in chain_params(PDBS / f"{DIMER}.pdb", ff_name, Path(tmp), None, hydrogen_mass)
            ]
            com = rx.join_table_parts(parts, com_r0_nm=1.5, com_k=1000.0).com
            ok = all(np.array_equal(np.asarray(com[k], float), np.asarray(dimer.com[k], float)) for k in com)
            detail = "" if ok else f"max |dwa| {np.abs(com['wa'] - dimer.com['wa']).max():.1e}"
            check(f"joined COM restraint == build_system's: {ff_name} hydrogen_mass {hydrogen_mass}", ok, detail)
            hmr = not np.array_equal(dimer.masses, dimer.element_masses)
            check(f"element masses kept apart from particle masses: {ff_name} {hydrogen_mass}", hmr)
    try:
        rx.join_table_parts(
            [rx.table_parts(rx.SystemParams.from_openmm(rx.build_system(PDBS / f"{MONOMER}.pdb", "gb99dms")[0]))] * 2,
            com_r0_nm=1.5,
        )
        check("COM between chains without element masses refused", False)
    except ValueError:
        check("COM between chains without element masses refused", True)
    try:
        rx.make_atom_tables(rx.make_spec([built[0]], "mixed"), [rx.table_parts(whole)])
        check("a system larger than the spec refused", False)
    except ValueError:
        check("a system larger than the spec refused", True)

# a fresh process: building tables (every kind) leaves JAX uninitialised and gives numpy only
HOST_ONLY = f"""
import jax
jax.config.update("jax_enable_x64", True)
from jax._src import xla_bridge
import numpy as np
import replix as rx
p, _, _ = rx.SystemParams.from_pdb("{PDBS / DIMER}.pdb", "gb99dms", com_restraint=True)
q, _, _ = rx.SystemParams.from_pdb("{PDBS / MONOMER}.pdb", "gb99dms")
systems = [rx.table_parts(p), rx.table_parts(q)]
spec = rx.make_spec(systems, "mixed", "pallas", "pallas", "float32", sizes=rx.system_sizes(systems))
t = rx.make_atom_tables(spec, systems)
t2 = rx.make_atom_tables(spec, [rx.join_table_parts(systems[1:])])
leaves = jax.tree.leaves([t, t2])
assert all(type(a) is np.ndarray for a in leaves), {{type(a) for a in leaves}}
assert not xla_bridge.backends_are_initialized(), "a JAX backend was started"
print("host only")
"""
r = subprocess.run([sys.executable, "-c", HOST_ONLY], capture_output=True, text=True)
check("tables built on the host only (numpy, no JAX backend)", r.returncode == 0, r.stderr[-2000:])

print("\nall passed" if not failed else f"\nFAILED: {failed}")
sys.exit(1 if failed else 0)
