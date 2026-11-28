"""Checks of the functional interface (everything ``replix`` exports): python checks/test_api.py [PDB_DIR]
(replix installed, uv pip install -e ".[cuda12,dev]" -c constraints.txt; or PYTHONPATH=src). Written for a GPU; on a
CPU the Pallas comparisons are skipped and the MD checks take a few minutes.

1. SystemParams: save / load round trip; loading and using one needs no openmm; the builder takes only TableParts.
2. Energies and forces of a padded batch: the three builders agree; equal to OpenMM (Reference platform) and to each
   system alone; the energy's derivatives (jax.grad, value_and_grad, a Hessian-vector product); the same for the dense
   XLA and Pallas implementations (float32 rounding).
3. Dynamic systems: a second set of systems made for the same spec reuses the compiled function (no retrace).
4. MD: Maxwell-Boltzmann starting velocities (variance, ghosts at rest), temperature after a short run, the
   timestep following the temperature, explicit velocities, the state as a value, MD == one-rung REMD, warmup calls,
   the anneal's schedule, frames without velocities.
5. REMD: records, layout and demultiplexing, the separate energy call, two runs of 6 swaps == one of 12, the state's
   temperatures (rungs, a start mid-permutation).
6. Mistakes raise ValueError naming what was expected.
"""

import sys
import tempfile
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

import replix as rx

PDBS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "examples"
NAMES = ["Ace-Ala-Nme", "Ace-Ala_Ace-Asp", "Ace-Ala-Nme"]  # the shipped PDBs: a capped monomer, a dimer
OTHERS = ["Ace-Ala_Ace-Asp", "Ace-Ala-Nme", "Ace-Ala_Ace-Asp"]  # another set that fits the first set's spec
GPU = jax.devices()[0].platform == "gpu"
failed = []


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        failed.append(name)


def atom_tables(systems, *args, **kwargs):
    """make_spec, then make_atom_tables (numpy), of SystemParams."""
    systems = [rx.table_parts(p) for p in systems]
    spec = rx.make_spec(systems, *args, **kwargs)
    return spec, rx.make_atom_tables(spec, systems)


def batch(systems, *args, **kwargs):
    """make_spec, make_atom_tables, then pair_tables: what the functions built from the spec take."""
    spec, tables = atom_tables(systems, *args, **kwargs)
    return spec, rx.pair_tables(spec, tables)


def build(names):
    built = [rx.build_system(PDBS / f"{n}.pdb", "gb99dms", hydrogen_mass=3.0, com_restraint=True) for n in names]
    return [b[0] for b in built], [rx.SystemParams.from_openmm(b[0], b[1]) for b in built], [b[2] for b in built]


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


systems, params, x0 = build(NAMES)
n_real = [p.n_atoms for p in params]

# ---------------------------------------------------------------------------------------------- 1. SystemParams
with tempfile.TemporaryDirectory() as tmp:
    params[1].save(f"{tmp}/p.npz")
    loaded = rx.SystemParams.load(f"{tmp}/p.npz")
    a, b = params[1].flat(), loaded.flat()
    check("SystemParams save/load", set(a) == set(b) and all(np.array_equal(a[k], b[k]) for k in a))
    for what, bad in (("a SystemParams", params), ("one TableParts", rx.table_parts(params[0]))):
        try:
            rx.make_spec(bad, "mixed")
            check(f"make_spec refuses {what}", False)
        except TypeError:
            check(f"make_spec refuses {what}", True)
    import subprocess

    code = (
        "import sys; sys.modules['openmm'] = None\n"
        "import jax; jax.config.update('jax_enable_x64', True)\nimport numpy as np, replix as rx\n"
        f"p = rx.SystemParams.load('{tmp}/p.npz'); s = [rx.table_parts(p)]\n"
        "spec = rx.make_spec(s, 'float64'); t = rx.make_atom_tables(spec, s)\n"
        "t = rx.pair_tables(spec, t)\n"
        "x = np.random.default_rng(0).normal(size=(1, spec.n_atoms, 3))\n"
        "print(float(rx.make_energy_fn(spec)(t, x)[0]))"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    check("load + energy without openmm", r.returncode == 0, r.stderr.strip()[-200:])

# ---------------------------------------------------------------------------------------------- 2. energies, forces
spec64, tables64 = batch(params, "float64")
x = rx.pad_positions(x0, spec64.n_atoms)
energy, force, both = rx.make_energy_fn(spec64), rx.make_force_fn(spec64), rx.make_energy_and_force_fn(spec64)
e, f1, (e2, f) = np.asarray(energy(tables64, x)), np.asarray(force(tables64, x)), map(np.asarray, both(tables64, x))
check(
    "the three builders agree",
    np.abs(e - e2).max() < 1e-9 and np.abs(f1 - f).max() < 1e-9,
    f"dE {np.abs(e - e2).max():.1e} dF {np.abs(f1 - f).max():.1e}",
)
xj = jnp.asarray(x)
value, grad = jax.value_and_grad(lambda y: energy(tables64, y).sum())(xj)
grad_both = jax.grad(lambda y: both(tables64, y)[0].sum())(xj)
check(
    "jax.grad of the energy == -forces (the analytic gradient)",
    np.abs(np.asarray(grad) + f).max() < 1e-9 and np.abs(np.asarray(grad_both) + f).max() < 1e-9,
    f"{np.abs(np.asarray(grad) + f).max():.1e}",
)
check("value_and_grad's value == the energies' sum", abs(float(value) - e.sum()) < 1e-8)
w = jnp.asarray(np.random.default_rng(1).normal(size=x.shape))
h = 1e-5
hw_fd = -(np.asarray(force(tables64, xj + h * w)) - np.asarray(force(tables64, xj - h * w))) / (2 * h)
hw = np.asarray(jax.grad(lambda y: jnp.vdot(jax.grad(lambda z: energy(tables64, z).sum())(y), w))(xj))
hw_force = np.asarray(jax.grad(lambda y: -jnp.vdot(both(tables64, y)[1], w))(xj))
err = max(np.abs(a - hw_fd).max() for a in (hw, hw_force)) / np.abs(hw_fd).max()
check("second derivatives (float64, XLA): H w from the energy and from the forces", err < 1e-5, f"rel {err:.1e}")
try:
    jax.jvp(lambda y: energy(tables64, y), (xj,), (w,))
    check("forward mode directly on the energy raises", False)
except TypeError:
    check("forward mode directly on the energy raises", True)
err_e = err_f = 0.0
for i, s in enumerate(systems):
    eo, fo = openmm_energy_forces(s, x0[i])
    err_e = max(err_e, abs(e[i] - eo) / max(1.0, abs(eo)))
    err_f = max(err_f, np.abs(f[i, : n_real[i]] - fo).max() / np.abs(fo).max())
check("energies vs OpenMM Reference (float64)", err_e < 1e-6, f"rel {err_e:.1e}")
check("forces vs OpenMM Reference (float64)", err_f < 1e-5, f"rel {err_f:.1e}")
check("no force on padding atoms", all(np.all(f[i, n_real[i] :] == 0) for i in range(3)))
r = int(np.argmin(n_real))  # the row with the most ghosts
assert spec64.n_atoms - n_real[r] >= 2, (spec64.n_atoms, n_real)
bads = []
for i, j in ((n_real[r], 0), (n_real[r], n_real[r] + 1)):  # a ghost moved onto a real atom / onto another ghost
    bad = x.copy()
    bad[r, i] = bad[r, j] + 0.01
    bads.append(bad)
placed = np.asarray(rx.place_ghosts(x, n_real))
moved = all(np.array_equal(np.asarray(rx.place_ghosts(b, n_real)), placed) for b in bads)
rule = True
for i, n in enumerate(n_real):  # ghost k at the real atoms' centroid + (100 + k, 0, 0) nm
    g = placed[i, n:] - x[i, :n].mean(0)
    rule &= np.allclose(g, np.stack([100.0 + np.arange(len(g)), 0 * g[:, 0], 0 * g[:, 0]], -1), atol=1e-9)
real = np.arange(x.shape[1])[None, :] < np.asarray(n_real)[:, None]  # (rows, n_atoms)
rule &= np.array_equal(placed[real], x[real])
check("place_ghosts: the ghost rule, real atoms untouched, misplaced ghosts moved back", bool(moved and rule))
eb, fb = (np.asarray(a) for a in both(tables64, bads[0]))
check("the energy / force functions move ghosts themselves", np.array_equal(eb, e2) and np.array_equal(fb, f))
alone_e = alone_f = 0.0
for i, p in enumerate(params):
    sp, tb = batch([p], "float64", atom_multiple=1)
    ea, fa = rx.make_energy_and_force_fn(sp)(tb, x0[i][None])
    alone_e = max(alone_e, abs(float(ea[0]) - e[i]))
    alone_f = max(alone_f, np.abs(np.asarray(fa[0]) - f[i, : n_real[i]]).max())
check("batched == alone (float64)", alone_e < 1e-8 and alone_f < 1e-8, f"dE {alone_e:.1e} dF {alone_f:.1e}")
# several conformations of one system: tables of a single system, any number of rows
sp1, tb1 = batch([params[0]], "float64")
xs = rx.pad_positions([x0[0], x0[0] + 0.01, x0[0]], sp1.n_atoms)
e1 = np.asarray(rx.make_energy_fn(sp1)(tb1, xs))
check("one system, many rows", e1.shape == (3,) and e1[0] == e1[2] and abs(e1[0] - e[0]) < 1e-8)
if GPU:  # same precision ("mixed": float32 terms), the two implementations
    spm, tbm = batch(params, "mixed")
    spp, tbp = batch(params, "mixed", "pallas", "pallas")
    em, fm = [np.asarray(a) for a in rx.make_energy_and_force_fn(spm)(tbm, x)]
    ep, fp = [np.asarray(a) for a in rx.make_energy_and_force_fn(spp)(tbp, x)]
    de, df = np.abs((ep - em) / em).max(), np.abs(fp - fm).max() / np.abs(fm).max()
    check("pallas vs dense (mixed)", de < 1e-5 and df < 1e-4, f"dE rel {de:.1e} dF rel {df:.1e}; E {np.round(em, 1)}")
    check("mixed vs float64", np.abs((em - e) / e).max() < 1e-4, f"dE rel {np.abs((em - e) / e).max():.1e}")
    grad_p = np.asarray(jax.grad(lambda y: rx.make_energy_fn(spp)(tbp, y).sum())(xj))
    err = np.abs(grad_p + fp).max() / np.abs(fp).max()
    check("jax.grad of the energy over the Pallas kernels == -forces", err < 1e-5, f"rel {err:.1e}")

# ---------------------------------------------------------------------------------------------- 3. dynamic systems
_, params_b, x0_b = build(OTHERS)
traces = []
spec, tables = batch(params, "mixed")
energy_mixed = rx.make_energy_fn(spec)


@jax.jit
def total(tables, x):
    traces.append(1)
    return energy_mixed(tables, x)


xa = jnp.asarray(rx.pad_positions(x0, spec.n_atoms))
total(tables, xa)
tables_b = rx.pair_tables(spec, rx.make_atom_tables(spec, [rx.table_parts(p) for p in params_b]))
xb = jnp.asarray(rx.pad_positions(x0_b, spec.n_atoms))
eb = np.asarray(total(tables_b, xb))
check("second set of systems: no retrace", len(traces) == 1)
parts_all = [rx.table_parts(p) for p in params + params_b]
sizes = rx.system_sizes(parts_all)
check("system_sizes covers both sets", all(sizes[k] <= v for k, v in spec.size_dict.items() if k in sizes))
# a dataset spec (slot sizes included) from one system admits every system, the Pallas bonded kernel too
for bonded in ("xla", "pallas"):
    one = rx.make_spec(parts_all[:1], "mixed", bonded=bonded, sizes=sizes, com=True)
    try:
        rx.make_atom_tables(one, parts_all)
        check(f"system_sizes spec fits the whole set ({bonded} bonded)", True)
    except ValueError as err:
        check(f"system_sizes spec fits the whole set ({bonded} bonded)", False, str(err))
ref = [
    float((lambda sp, tb: rx.make_energy_fn(sp)(tb, xi[None])[0])(*batch([p], "mixed", atom_multiple=1)))  # noqa: B023
    for p, xi in zip(params_b, x0_b, strict=False)
]
check("second set: energies == alone", np.abs(eb - ref).max() < 2e-3, f"{np.abs(eb - ref).max():.1e}")
try:
    small = [rx.table_parts(params[0])]  # the monomer's spec does not hold the dimer
    rx.make_atom_tables(rx.make_spec(small, "mixed"), [rx.table_parts(p) for p in params])
    check("too-large systems refused", False)
except (ValueError, AssertionError):
    check("too-large systems refused", True)
host_spec, host_tables = atom_tables(params, "mixed")
for what, call in (
    ("per-atom tables refused", lambda: rx.make_energy_and_force_fn(host_spec)(host_tables, xa)),
    ("pair_tables twice refused", lambda: rx.pair_tables(spec, tables)),
):
    try:
        call()
        check(what, False)
    except ValueError as err:
        check(what, "pair_tables" in str(err), str(err))

# ---------------------------------------------------------------------------------------------- 4. MD
integ = dict(timestep_fs=4.0, friction=1.0, hot_timestep_fs=[3.0, 2.0], timestep_cutoff_k=[450.0, 700.0])
xmin = rx.minimize_with_constraints(both, tables64, params, x0)  # constrained starts, on the float64 spec


def violation(xs, system):  # largest relative constraint violation of structures xs (..., n_atoms, 3) of a system
    pairs, d0 = params[system].constraints
    d = np.linalg.norm(xs[..., pairs[:, 0], :] - xs[..., pairs[:, 1], :], axis=-1)
    return float(np.abs(d / d0 - 1.0).max())


check("minimized structures satisfy the constraints", max(violation(xi, i) for i, xi in enumerate(xmin)) < 1e-7)
xm = rx.pad_positions(xmin, spec.n_atoms)
md = rx.make_md(spec, n_steps=50, **integ)  # no frames: run -> (state, {nan_events})
key = jax.random.split(jax.random.PRNGKey(0), 3)  # one root key per run
big = np.repeat(xm, 200, 0)  # 600 runs: 200 of each system
mdb = rx.make_md(spec, n_steps=2000, system_of_run=np.repeat(np.arange(3), 200), **integ)
st = mdb.init(tables, big, 300.0, jax.random.split(jax.random.PRNGKey(0), 600))
v = np.asarray(st.velocities).reshape(3, 200, spec.n_atoms, 3)
ok = True
for i, p in enumerate(params):
    kt = (v[i, :, : n_real[i]] ** 2 * p.masses[None, :, None]).mean() / rx.KB  # <m v^2> / kB = T per component
    ok &= abs(kt - 300.0) < 6.0 and np.all(v[i, :, n_real[i] :] == 0)
check("Maxwell-Boltzmann velocities: T, ghosts at rest", bool(ok), f"T ~ {kt:.1f}")
bad = xm.copy()
padded = [i for i in range(3) if n_real[i] < spec.n_atoms]
bad[padded, -1] = bad[padded, 0]  # the last atom (a ghost) of each row with padding on top of atom 0
st_bad = md.init(tables, bad, 300.0, key)
st_ok = md.init(tables, xm, 300.0, key)
same = np.array_equal(np.asarray(st_bad.positions), np.asarray(st_ok.positions))
same &= bool(padded) and bool(np.all(np.isfinite(st_bad.potential)))
check("MD init moves padding atoms to the ghost positions", same)
st, _ = mdb.run(tables, st)
v = np.asarray(st.velocities).reshape(3, 200, spec.n_atoms, 3)
dof = [3 * n - len(p.constraints[0]) - 3 for n, p in zip(n_real, params, strict=False)]
T = [
    (v[i, :, : n_real[i]] ** 2 * params[i].masses[None, :, None]).sum((1, 2)).mean() / (dof[i] * rx.KB)
    for i in range(3)
]
check("MD holds 300 K (8 ps, 200 copies per system)", all(abs(t - 300.0) < 12.0 for t in T), str(np.round(T, 1)))
xs = np.asarray(st.positions).reshape(3, 200, spec.n_atoms, 3)
viol = max(violation(xs[i], i) for i in range(3))
check("MD constraints kept", viol < 1e-5, f"{viol:.1e}")
# timestep from the temperature: a run at 800 K (2 fs tier) == the same run under a fixed 2 fs integrator
s0 = md.init(tables, xm, np.array([300.0, 500.0, 800.0]), key)
s1, _ = md.run(tables, s0)
s2, _ = rx.make_md(
    spec, n_steps=50, **{**integ, "timestep_fs": 2.0, "hot_timestep_fs": None, "timestep_cutoff_k": None}
).run(tables, s0)
d_hot = np.abs(np.asarray(s1.positions[2]) - np.asarray(s2.positions[2])).max()
d_cold = np.abs(np.asarray(s1.positions[0]) - np.asarray(s2.positions[0])).max()
check("timestep follows temperature", d_hot < 1e-9 and d_cold > 1e-4, f"800 K run {d_hot:.1e}, 300 K run {d_cold:.1e}")
sv = md.init(tables, xm, 300.0, key, velocities=np.zeros_like(xm))
check(
    "explicit velocities",
    np.all(np.asarray(sv.velocities) == 0)
    and np.allclose(np.asarray(sv.potential), np.asarray(rx.make_energy_fn(spec)(tables, xm)), atol=1e-3),
)
check(
    "md.energies == the state's potentials", np.allclose(np.asarray(md.energies(tables, sv)), np.asarray(sv.potential))
)
s0 = md.init(tables, xm, 300.0, key)
sd, _ = md.run(tables, s0)
check(
    "md.run advances, leaves its argument as it was",
    int(sd.iteration) == 1
    and int(s0.iteration) == 0
    and not np.array_equal(np.asarray(sd.positions), np.asarray(rx.place_ghosts(xm, n_real)))
    and np.array_equal(np.asarray(s0.positions), np.asarray(rx.place_ghosts(xm, n_real))),
)
s4 = s0
for _ in range(4):
    s4, _ = md.run(tables, s4)
r1 = rx.make_remd(spec, n_states=[1, 1, 1], n_steps=200, steps_per_swap=50, **integ)
rs, _ = r1.run(tables, r1.init(tables, xm, [300.0] * 3, key))
check(
    "4 MD calls of 50 steps == one-rung REMD, 4 swap intervals",
    np.array_equal(np.asarray(rs.positions), np.asarray(s4.positions)),
)
mdf = rx.make_md(spec, n_steps=200, steps_per_frame=50, **integ)
sf, recf = mdf.run(tables, s0)
check(
    "MD frames recorded on the device == the states of 4 calls",
    recf["positions"].shape == (4, 3, spec.n_atoms, 3)
    and recf["velocities"].shape == (4, 3, spec.n_atoms, 3)
    and recf["potential"].shape == (4, 3)
    and list(recf["frame_iterations"]) == [1, 2, 3, 4]
    and np.array_equal(recf["positions"][-1], np.asarray(s4.positions, np.float32))
    and np.array_equal(np.asarray(sf.positions), np.asarray(s4.positions)),
    str(sorted(recf)),
)
s100, _ = md.run(tables, s0, 100)
check(
    "md.run(tables, state, n_steps) overrides the count",
    int(s100.iteration) == 1 and np.all(np.isfinite(np.asarray(s100.positions))),
)
cold, _ = md.run(tables, s0._replace(temperatures=jnp.full(3, 250.0)))
check(
    "temperatures changed with _replace",
    np.allclose(np.asarray(cold.temperatures), 250.0)
    and not np.array_equal(np.asarray(cold.positions), np.asarray(sd.positions)),
)
sx, recx = rx.make_md(spec, n_steps=200, steps_per_frame=50, record_velocities=False, **integ).run(tables, s0)
check(
    "record_velocities=False: the same run, no velocity frames",
    "velocities" not in recx
    and np.array_equal(recx["positions"], recf["positions"])
    and np.array_equal(np.asarray(sx.velocities), np.asarray(sf.velocities)),
)
sw, recw = md.run(tables, s0, warmup=True)
check(
    "a warmup call: its own counter and streams, nothing recorded",
    (int(sw.iteration), int(sw.warmup_iteration)) == (0, 1)
    and sorted(recw) == ["nan_events"]
    and not np.array_equal(np.asarray(sw.positions), np.asarray(sd.positions)),
)
# the anneal: update k of n at T_start + (k / n) (T_final - T_start), each a warmup call
target = np.array([400.0, 500.0, 350.0])
sa, reca = md.anneal(tables, s0, target, 200, 50)
by_hand = s0
for k in range(1, 5):
    held = target if k == 4 else 300.0 + (k / 4) * (target - 300.0)
    by_hand, _ = md.run(tables, by_hand._replace(temperatures=jnp.asarray(held)), 50, warmup=True)
check(
    "md.anneal: ends at the final temperature, 4 updates on the warmup counter == the ramp by hand",
    np.array_equal(np.asarray(sa.temperatures), target)
    and int(sa.warmup_iteration) == 4
    and int(sa.iteration) == 0
    and sorted(reca) == ["nan_events"]
    and np.array_equal(np.asarray(sa.positions), np.asarray(by_hand.positions)),
)
sh, _ = md.anneal(tables, sa, 450.0, 100, 50)  # a scalar: every run; a hold is a ramp to where the state is
sh2, _ = md.anneal(tables, sh, 450.0, 50, 50)
check(
    "md.anneal: a scalar final temperature, then a hold",
    np.allclose(np.asarray(sh.temperatures), 450.0) and np.allclose(np.asarray(sh2.temperatures), 450.0),
)

# ---------------------------------------------------------------------------------------------- 5. REMD
ladders = [rx.geometric_temps(300.0, 900.0, n) for n in (4, 3, 4)]
keys = np.stack([np.asarray(rx.run_key(0, n)) for n in NAMES])
starts = [np.repeat(xi[None], len(l), 0) for xi, l in zip(xmin, ladders, strict=False)]
remd = rx.make_remd(
    spec,
    n_states=[4, 3, 4],
    timestep_fs=4.0,
    n_steps=300,
    steps_per_swap=25,
    steps_per_frame=50,
    friction=1.0,
    hot_timestep_fs=[3.0, 2.0],
    timestep_cutoff_k=[450.0, 700.0],
)
zero_v = np.zeros((11, spec.n_atoms, 3))
state = remd.init(tables, starts, ladders, keys, velocities=zero_v)
state, _ = remd.run(tables, state, 100, warmup=True)
state, rec = remd.run(tables, state)
check(
    "records",
    rec["states"].shape == (12, 11)
    and list(rec["iterations"]) == list(range(1, 13))
    and rec["potential"].shape == (12, 11)
    and [a.shape for a in rec["accepted"]] == [(12, 3), (12, 2), (12, 3)]
    and list(rec["frame_iterations"]) == [2, 4, 6, 8, 10, 12]
    and rec["positions"].shape == (6, 11, spec.n_atoms, 3),
    str(rec["positions"].shape),
)
lay = remd.layout_for(tables)
check(
    "layout",
    lay.slices == [slice(0, 4), slice(4, 7), slice(7, 11)] and list(lay.system_index) == [0] * 4 + [1] * 3 + [2] * 4,
)
check(
    "final frame == final state",
    np.array_equal(rec["positions"][-1], np.asarray(state.positions, np.float32))
    and np.array_equal(rec["states"][-1], remd.rungs(state)[1]),
)
check(
    "each run's replicas hold a permutation of its rungs",
    all(
        np.array_equal(np.sort(rec["states"][:, sl], axis=1), np.tile(np.arange(sl.stop - sl.start), (12, 1)))
        for sl in lay.slices
    ),
)
demux = remd.demultiplex(rec)
ok = True
for k, sl in enumerate(lay.slices):  # demux[k][0][frame, rung] is the frame of the replica holding that rung
    st = rec["states"][rec["frame_iterations"] - 1][:, sl]
    for f in range(6):
        for r in range(sl.stop - sl.start):
            ok &= np.array_equal(demux[k][0][f, st[f, r]], rec["positions"][f, sl][r])
check("demultiplex", bool(ok))
# the same positions through two compiled graphs (the propagation's, grouped by system; the energy call's, per row):
# equal to float32 rounding of the force terms in "mixed", to float64 rounding in "float64"
U = np.asarray(remd.energies(tables, state))
rel = np.abs((U - np.asarray(state.potential)) / U).max()
check("remd.energies == the propagation's potentials (mixed)", rel < 1e-6, f"rel {rel:.1e}")
remd64 = rx.make_remd(spec64, n_states=[4, 3, 4], timestep_fs=4.0, n_steps=50, steps_per_swap=25)
state64, _ = remd64.run(tables64, remd64.init(tables64, starts, ladders, keys, velocities=zero_v))
d64 = np.abs(np.asarray(remd64.energies(tables64, state64)) - np.asarray(state64.potential)).max()
check("remd.energies == the propagation's potentials (float64)", d64 < 1e-9, f"{d64:.1e}")
proposed = sum(int(p.sum()) for p in rec["proposed"])
check("swaps proposed and potentials finite", proposed > 0 and np.all(np.isfinite(rec["potential"])))
state_mb = remd.init(tables, starts, ladders, jax.random.split(jax.random.PRNGKey(3), 3))  # Maxwell-Boltzmann
vt = np.asarray(state_mb.velocities)
check("REMD starting velocities scale with the rung", (vt[3] ** 2).mean() > 1.5 * (vt[0] ** 2).mean())
s6 = remd.init(tables, starts, ladders, keys, velocities=zero_v)
s6, _ = remd.run(tables, s6, 100, warmup=True)
s6, _ = remd.run(tables, s6, 150)
s6, rec6 = remd.run(tables, s6, 150)  # 2 x 6 swaps == 12
check("REMD two runs of 6 swaps == one of 12", np.array_equal(np.asarray(s6.positions), np.asarray(state.positions)))
remd_x = rx.make_remd(spec, [4, 3, 4], 4.0, 50, steps_per_swap=25, steps_per_frame=25, record_velocities=False)
_, rec_x = remd_x.run(tables, remd_x.init(tables, starts, ladders, keys, velocities=zero_v))
check(
    "REMD without velocity frames: demultiplex gives positions only",
    "velocities" not in rec_x
    and rec_x["positions"].shape == (2, 11, spec.n_atoms, 3)
    and all(
        pos.shape[:2] == (2, n) and vel is None
        for (pos, vel), n in zip(remd_x.demultiplex(rec_x), (4, 3, 4), strict=True)
    ),
)
demux6 = remd.demultiplex(rec6)  # the second call's records carry their own iterations (7 .. 12)
check(
    "demultiplex of a later call's records",
    list(rec6["iterations"]) == list(range(7, 13))
    and all(
        np.array_equal(a[0], b[0][3:]) and np.array_equal(a[1], b[1][3:]) for a, b in zip(demux6, demux, strict=True)
    ),
)
lads, rungs = remd.rungs(state)
held = np.asarray(state.temperatures)
check(
    "state temperatures: per run a permutation of its ladder",
    all(np.allclose(l, ld) for l, ld in zip(lads, ladders, strict=False))
    and all(np.allclose(held[sl], ladders[k][rungs[sl]]) for k, sl in enumerate(lay.slices)),
)
# a start mid-permutation (as a resume does): init from the held temperatures continues the same trajectory
again = remd.init(tables, np.asarray(state.positions), held, keys, velocities=np.asarray(state.velocities))
again = again._replace(
    potential=state.potential, iteration=state.iteration, warmup_iteration=state.warmup_iteration, odd=state.odd
)
a1, _ = remd.run(tables, state, 75)
a2, _ = remd.run(tables, again, 75)
# init places the ghosts afresh off the drifted centroid, where they contribute exactly zero: real atoms must match
real = np.arange(spec.n_atoms)[None, :] < np.asarray(n_real)[lay.system_index][:, None]
same = np.array_equal(np.asarray(a1.positions)[real], np.asarray(a2.positions)[real])
same &= np.array_equal(np.asarray(a1.velocities), np.asarray(a2.velocities))
same &= np.array_equal(np.asarray(a1.potential), np.asarray(a2.potential))
check("REMD resumed from its temperatures == continued (real atoms, velocities, potentials)", bool(same))

# ---------------------------------------------------------------------------------------------- 6. mistakes
mistakes = {
    "make_spec: an unknown dtype": lambda: rx.make_spec([rx.table_parts(params[0])], "double"),
    "make_spec: an unknown pair_mode": lambda: rx.make_spec([rx.table_parts(params[0])], "mixed", "sparse"),
    "energy: positions of the wrong atom count": lambda: energy(tables64, x[:, :-1]),
    "energy: rows that are not one per system": lambda: energy(tables64, x[:2]),
    "md.init: one bare structure": lambda: md.init(tables, xmin[0], 300.0, key),
    "md.init: one key for all runs": lambda: md.init(tables, xm, 300.0, jax.random.PRNGKey(0)),
    "md.run: a step count steps_per_frame does not divide": lambda: mdf.run(tables, s0, 75),
    "md.anneal: updates that do not divide the ramp": lambda: md.anneal(tables, s0, 400.0, 120, 50),
    "make_md: a hot timestep without its cutoff": lambda: rx.make_md(spec, 4.0, 50, hot_timestep_fs=2.0),
    "make_remd: steps_per_frame not a multiple of steps_per_swap": lambda: rx.make_remd(spec, 4, 4.0, 100, 25, 30),
    "remd.init: equal temperatures in a run": lambda: remd.init(
        tables, starts, [ladders[0][[0, 0, 1, 2]], *ladders[1:]], keys
    ),
    "remd.init: too few temperatures": lambda: remd.init(tables, starts, ladders[:2], keys),
    "remd.demultiplex: records without frames": lambda: remd.demultiplex(remd.run(tables, state, 25, warmup=True)[1]),
}
for what, call in mistakes.items():
    try:
        call()
        check(f"ValueError for {what}", False, "nothing raised")
    except ValueError as err:
        check(f"ValueError for {what}", True, str(err).splitlines()[0][:90])
    except Exception as err:
        check(f"ValueError for {what}", False, f"{type(err).__name__}: {err}"[:160])
print("\nALL PASSED" if not failed else f"\nFAILED: {failed}")
sys.exit(1 if failed else 0)
