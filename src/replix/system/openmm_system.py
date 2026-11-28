"""Everything replix reads from an OpenMM ``System``: force-field parameters, flat-bottom torsion restraints,
distance constraints and masses (``params.SystemParams.from_openmm``; ``dynamics.make_energy`` turns a System into its
JAX energy).

The force-field parameter extraction (``extract_amber_params`` and its helpers) is adapted from
transferable-samplers' JAX amber energy and returns numpy arrays (``energy`` converts them itself).
openmm is only imported inside the functions, so the rest of the package runs without it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..kernels.nonbonded import neck_matrix

R_GAS = 8.314462618e-3  # kJ/(mol*K)
# generate_remd.FLAT_BOTTOM_TORSION_EXPR: the chirality / omega restraints generate_remd.py adds
FLAT_BOTTOM_TORSION_EXPR = "0.5*k*max(0, min(dtheta, twopi-dtheta) - tol)^2; dtheta = abs(theta-theta0)"
# build.add_com_restraint: two-chain flat-bottom centre-of-mass restraint (CustomCentroidBondForce, per-bond r0 and k)
COM_RESTRAINT_EXPR = "0.5*k*max(0, distance(g1, g2) - r0)^2"

_ARRAY_KEYS = (
    "bond_indices",
    "bond_k",
    "bond_r0",
    "angle_indices",
    "angle_k",
    "angle_theta0",
    "torsion_indices",
    "torsion_k",
    "torsion_n",
    "torsion_phase",
    "nb_charge",
    "nb_sigma",
    "nb_epsilon",
    "nb_exclusions",
    "exc_indices",
    "exc_chargeprod",
    "exc_sigma",
    "exc_epsilon",
    "gb_offset_radius",
    "gb_scaled_radius",
    "gb_charge",
    "gb_alpha",
    "gb_beta",
    "gb_gamma",
    "gb_neck_index",
    "gb_neck_weight",
    "gb_neck_m0_table",
    "gb_neck_d0_table",
)
# Keys of the format before per-atom parameters (whole-system (n, n) matrices); SystemParams.from_flat rejects them.
_PAIR_MATRIX_KEYS = ("nb_pair_mask", "nb_sigma_ij", "nb_eps_ij", "nb_qq_ij", "gb_qq", "gb_neck_m0", "gb_neck_d0")


def extract_com_restraint(system: Any, n_atoms: int | None = None) -> dict | None:
    """The CustomCentroidBondForce of ``build.add_com_restraint`` as {wa, wb: (n_atoms,) group weights normalized
    to 1 (zero elsewhere, padded to ``n_atoms``), r0 (nm), k (kJ/mol/nm^2)}, or None if the system has none.
    """
    import openmm

    forces = [f for f in system.getForces() if isinstance(f, openmm.CustomCentroidBondForce)]
    if not forces:
        return None
    if len(forces) != 1 or forces[0].getNumBonds() != 1:
        raise ValueError("CustomCentroidBondForce: expected one COM restraint with one bond")
    force = forces[0]
    names = [force.getPerBondParameterName(i) for i in range(force.getNumPerBondParameters())]
    if force.getEnergyFunction() != COM_RESTRAINT_EXPR or names != ["r0", "k"]:
        raise ValueError(
            f"CustomCentroidBondForce {force.getEnergyFunction()!r} with parameters {names}: only the COM restraint "
            f"{COM_RESTRAINT_EXPR!r} with per-bond r0, k is supported"
        )
    n_atoms = system.getNumParticles() if n_atoms is None else n_atoms
    w = []
    for gi in range(2):
        atoms, weights = force.getGroupParameters(gi)
        wg = np.zeros(n_atoms)
        wg[list(atoms)] = np.asarray(weights) / np.sum(weights)
        w.append(wg)
    groups, (r0, k) = force.getBondParameters(0)
    if list(groups) != [0, 1]:
        raise ValueError(f"CustomCentroidBondForce: the COM restraint's bond joins groups {list(groups)}, expected [0, 1]")
    return dict(wa=w[0], wb=w[1], r0=np.float64(r0), k=np.float64(k))


def particle_masses(system: Any) -> np.ndarray:
    """Atomic masses in daltons, ``(N,)``."""
    from openmm import unit

    return np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())])


def distance_constraints(system: Any) -> tuple[np.ndarray, np.ndarray]:
    """(pairs (n_c, 2), distances (n_c,) nm) of the system's distance constraints."""
    from openmm import unit

    cons = [system.getConstraintParameters(i) for i in range(system.getNumConstraints())]
    pairs = np.array([(i, j) for i, j, _ in cons], dtype=int).reshape(-1, 2)
    return pairs, np.array([d.value_in_unit(unit.nanometer) for _, _, d in cons])


def extract_flat_bottom_restraints(system: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(quads, theta0, tol, k) from every CustomTorsionForce with generate_remd's flat-bottom expression."""
    import openmm

    quads, theta0, tol, k = [], [], [], []
    for force in system.getForces():
        if not isinstance(force, openmm.CustomTorsionForce):
            continue
        names = [force.getPerTorsionParameterName(i) for i in range(force.getNumPerTorsionParameters())]
        if (
            force.getEnergyFunction() != FLAT_BOTTOM_TORSION_EXPR
            or names != ["theta0", "tol", "k"]
            or force.getNumGlobalParameters() != 1
            or force.getGlobalParameterName(0) != "twopi"
            or abs(force.getGlobalParameterDefaultValue(0) - 2 * np.pi) > 1e-12
        ):
            raise ValueError(
                f"CustomTorsionForce {force.getEnergyFunction()!r} with parameters {names}: only the flat-bottom "
                f"restraint {FLAT_BOTTOM_TORSION_EXPR!r} with per-torsion theta0, tol, k and global twopi is supported"
            )
        for i in range(force.getNumTorsions()):
            a, b, c, d, (t0, tl, kk) = force.getTorsionParameters(i)
            quads.append((a, b, c, d))
            theta0.append(t0)
            tol.append(tl)
            k.append(kk)
    return np.array(quads, np.int32).reshape(-1, 4), np.array(theta0), np.array(tol), np.array(k)


def extract_amber_params(system: Any, temperature: float = 310.0) -> dict[str, Any]:
    """Force-field parameters of an OpenMM ``System`` as a dict of numpy arrays and Python scalars.

    Everything is per atom or per term, nothing per pair: the bonded terms, the 1-4 exceptions and the nonbonded
    exclusions as index lists, charge / sigma / epsilon and the GB parameters per atom, and for a GBNeck2 model each
    atom's interpolation indices and weights into OpenMM's global 21 x 21 neck tables (stored once).
    ``energy.energy_tables`` forms the pair matrices (Lorentz-Berthelot, charge products, neck lookups). So the
    parameters of a system made of several chains are those of its chains concatenated, indices offset (no exclusion,
    exception or bonded term crosses chains), in any chain order.
    """
    import openmm

    p: dict[str, Any] = {
        "n_atoms": system.getNumParticles(),
        "kt_inv": 1.0 / (R_GAS * temperature),
        "nb_use_cutoff": False,
        "nb_cutoff": 0.0,
        "nb_krf": 0.0,
        "nb_crf": 0.0,
        "gb_prefactor": 0.0,
        "gb_sa_factor": 0.0,
        "gb_probe_radius": 0.0,
        "gb_dielectric_offset": 0.0,
        "gb_use_cutoff": False,
        "gb_cutoff": 0.0,
        "gb_kappa": 0.0,
        "gb_neck_scale": 0.0,
        "gb_neck_offset": 0.0,
        "gb_neck_cut": 0.0,
    }
    arrays: dict[str, np.ndarray | None] = dict.fromkeys(_ARRAY_KEYS)
    # read elsewhere (``extract_flat_bottom_restraints``, ``extract_com_restraint``) or without an energy
    elsewhere = (openmm.CustomTorsionForce, openmm.CustomCentroidBondForce, openmm.CMMotionRemover)
    extractors = {
        openmm.HarmonicBondForce: lambda f: _extract_bonds(f, arrays),
        openmm.HarmonicAngleForce: lambda f: _extract_angles(f, arrays),
        openmm.PeriodicTorsionForce: lambda f: _extract_torsions(f, arrays),
        openmm.NonbondedForce: lambda f: _extract_nonbonded(f, arrays, p),
        openmm.CustomGBForce: lambda f: _extract_custom_gb(f, arrays, p),
    }
    seen = set()
    for force in system.getForces():
        kind = next((k for k in extractors if isinstance(force, k)), None)
        if kind is None:
            if not isinstance(force, elsewhere):
                raise ValueError(
                    f"{type(force).__name__}: a force replix has no term for (it would be dropped silently). Supported: "
                    f"{', '.join(k.__name__ for k in (*extractors, *elsewhere))}"
                )
            continue
        if kind in seen:
            raise ValueError(f"more than one {kind.__name__}: replix reads one of each")
        seen.add(kind)
        extractors[kind](force)
    missing = [k.__name__ for k in (openmm.NonbondedForce, openmm.CustomGBForce) if k not in seen]
    if missing:
        raise ValueError(
            f"the System has no {' or '.join(missing)}: replix simulates implicit-solvent systems (GB99dms, "
            "ff14SBonlysc + implicit/gbn2, ff14SB + implicit/obc1), not vacuum ones"
        )
    p.update(arrays)
    return p


# ---------------------------------------------------------------------- #
# Parameter extraction helpers (numpy, host side)
# ---------------------------------------------------------------------- #


def _extract_bonds(force: Any, out: dict) -> None:
    n = force.getNumBonds()
    if n == 0:
        return
    idx, k, r0 = np.zeros((n, 2), np.int32), np.zeros(n), np.zeros(n)
    for i in range(n):
        p1, p2, length, force_k = force.getBondParameters(i)
        idx[i] = (p1, p2)
        r0[i] = length.value_in_unit(length.unit)
        k[i] = force_k.value_in_unit(force_k.unit)
    out.update(bond_indices=idx, bond_k=k, bond_r0=r0)


def _extract_angles(force: Any, out: dict) -> None:
    n = force.getNumAngles()
    if n == 0:
        return
    idx, k, theta0 = np.zeros((n, 3), np.int32), np.zeros(n), np.zeros(n)
    for i in range(n):
        p1, p2, p3, angle, force_k = force.getAngleParameters(i)
        idx[i] = (p1, p2, p3)
        theta0[i] = angle.value_in_unit(angle.unit)
        k[i] = force_k.value_in_unit(force_k.unit)
    out.update(angle_indices=idx, angle_k=k, angle_theta0=theta0)


def _extract_torsions(force: Any, out: dict) -> None:
    n = force.getNumTorsions()
    if n == 0:
        return
    idx, k, per, phase = np.zeros((n, 4), np.int32), np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        p1, p2, p3, p4, periodicity, ph, force_k = force.getTorsionParameters(i)
        idx[i] = (p1, p2, p3, p4)
        per[i] = periodicity
        phase[i] = ph.value_in_unit(ph.unit)
        k[i] = force_k.value_in_unit(force_k.unit)
    out.update(torsion_indices=idx, torsion_k=k, torsion_n=per, torsion_phase=phase)


def _extract_nonbonded(force: Any, out: dict, p: dict) -> None:
    from openmm import NonbondedForce, unit

    n = force.getNumParticles()
    charge, sigma, epsilon = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        q, sig, eps = force.getParticleParameters(i)
        charge[i] = q.value_in_unit(unit.elementary_charge)
        sigma[i] = sig.value_in_unit(unit.nanometer)
        epsilon[i] = eps.value_in_unit(unit.kilojoule_per_mole)

    method = force.getNonbondedMethod()
    if method not in (NonbondedForce.NoCutoff, NonbondedForce.CutoffNonPeriodic):
        raise ValueError("NonbondedForce: a periodic nonbonded method; replix supports NoCutoff and CutoffNonPeriodic")
    cutoff = force.getCutoffDistance().value_in_unit(unit.nanometer)
    rf_dielectric = force.getReactionFieldDielectric()
    p["nb_cutoff"] = cutoff
    p["nb_krf"] = (1.0 / cutoff**3) * (rf_dielectric - 1.0) / (2.0 * rf_dielectric + 1.0)
    p["nb_crf"] = (1.0 / cutoff) * (3.0 * rf_dielectric) / (2.0 * rf_dielectric + 1.0)
    p["nb_use_cutoff"] = method != NonbondedForce.NoCutoff

    exclusions: set[tuple[int, int]] = set()
    exc_idx, exc_qq, exc_sig, exc_eps = [], [], [], []
    for i in range(force.getNumExceptions()):
        p1, p2, chg_prod, sig, eps = force.getExceptionParameters(i)
        chg_val = chg_prod.value_in_unit(unit.elementary_charge**2)
        eps_val = eps.value_in_unit(unit.kilojoule_per_mole)
        exclusions.add((min(p1, p2), max(p1, p2)))
        if abs(chg_val) > 0.0 or abs(eps_val) > 0.0:  # nonzero exceptions are 1-4 interactions
            exc_idx.append([p1, p2])
            exc_qq.append(chg_val)
            exc_sig.append(sig.value_in_unit(unit.nanometer))
            exc_eps.append(eps_val)

    out.update(
        nb_charge=charge,
        nb_sigma=sigma,
        nb_epsilon=epsilon,
        nb_exclusions=np.array(sorted(exclusions), np.int32).reshape(-1, 2),  # (i < j), the 1-4 exceptions included
    )
    if exc_idx:
        out.update(
            exc_indices=np.asarray(exc_idx, np.int32),
            exc_chargeprod=np.asarray(exc_qq),
            exc_sigma=np.asarray(exc_sig),
            exc_epsilon=np.asarray(exc_eps),
        )


ELECTRIC_CONSTANT = 138.935485  # kJ nm / (mol e^2), as written in OpenMM's GB expressions


def _constants(expr: str) -> dict[str, float]:
    """The numeric ``name=value`` definitions that follow the formula in an OpenMM custom expression
    (``formula; solventDielectric=78.5; kappa=0.7; radius=or+offset`` -> solventDielectric and kappa).
    """
    constants = {}
    for definition in expr.split(";")[1:]:
        name, _, value = definition.partition("=")
        try:
            constants[name.strip()] = float(value)
        except ValueError:  # defined by a sub-expression (radius=or+offset), not a number
            pass
    return constants


def _extract_custom_gb(force: Any, out: dict, p: dict) -> None:
    """``CustomGBForce`` of a GBNeck2 model as OpenMM writes it (GB99dms' script, ``implicit/gbn2.xml``): per-atom
    alpha/beta/gamma, neck integral tables, Debye-Hueckel kappa, ACE surface term; or of OBC (``implicit/obc1.xml``:
    global tanh coefficients, read from the Born-radius expression, no neck, no salt). A ``CustomGBForce`` keeps its
    constants only inside its expression strings, so they are read from the ``name=value`` definitions there
    (``_constants``); the neck tables are read back from the force's tabulated functions.
    """
    import openmm

    n = force.getNumParticles()
    names = [force.getPerParticleParameterName(i) for i in range(force.getNumPerParticleParameters())]
    params = np.array([force.getParticleParameters(i) for i in range(n)], dtype=float).reshape(n, len(names))
    col = {name: params[:, j] for j, name in enumerate(names)}
    gbneck2 = {"alpha", "beta", "gamma", "radindex"} <= col.keys()
    if not gbneck2 and set(names) != {"charge", "or", "sr"}:
        raise ValueError(f"Neither a GBNeck2 nor an OBC CustomGBForce (per-particle parameters {names})")
    charge, offset_radius, scaled_radius = col["charge"], col["or"], col["sr"]

    self_expr = force.getEnergyTermParameters(0)[0]
    sa_expr = force.getEnergyTermParameters(1)[0]
    pair_expr = force.getEnergyTermParameters(2)[0]
    i_expr = force.getComputedValueParameters(0)[1]
    energy, integral = _constants(self_expr), _constants(i_expr)
    assert _constants(sa_expr) == _constants(pair_expr) == energy, (self_expr, sa_expr, pair_expr)

    assert self_expr.startswith(f"-0.5*{ELECTRIC_CONSTANT}*"), self_expr
    solvent_d, solute_d = energy["solventDielectric"], energy["soluteDielectric"]
    p["gb_prefactor"] = -ELECTRIC_CONSTANT * (1.0 / solute_d - 1.0 / solvent_d)
    p.update(gb_electric_constant=ELECTRIC_CONSTANT, gb_solute_dielectric=solute_d, gb_solvent_dielectric=solvent_d)
    p["gb_kappa"] = energy["kappa"]
    if p["gb_kappa"] > 0 and "exp(-kappa*B)" not in self_expr:
        raise ValueError(f"kappa > 0 but no Debye-Hueckel screening in: {self_expr}")
    p["gb_dielectric_offset"] = energy["offset"]
    p["gb_use_cutoff"] = energy["cutoff"] > 0
    p["gb_cutoff"] = energy["cutoff"]
    if gbneck2:  # per-atom tanh coefficients
        alpha, beta, gamma = col["alpha"], col["beta"], col["gamma"]
    else:  # OBC (implicit/obc1.xml, obc2.xml): global ones in B = 1/(1/or-tanh(a*psi-b*psi^2+g*psi^3)/radius)
        alpha, beta, gamma = _obc_tanh_coefficients(force.getComputedValueParameters(1)[1])
    out.update(gb_alpha=np.broadcast_to(alpha, n).copy(), gb_beta=np.broadcast_to(beta, n).copy())
    out.update(gb_gamma=np.broadcast_to(gamma, n).copy())

    if "Ineck" in i_expr:  # neck integral: neckScale*step(R1+R2+neckCut-r)*m0/(1+100(r-d0)^2+3e5(r-d0)^6)
        assert "0.3*1000000*(r-getd0(radindex1,radindex2))^6" in i_expr, i_expr
        tables = {}
        for k in range(force.getNumTabulatedFunctions()):
            fn = force.getTabulatedFunction(k)
            assert isinstance(fn, openmm.Discrete2DFunction), type(fn)
            xs, ys, vals = fn.getFunctionParameters()
            tables[force.getTabulatedFunctionName(k)] = np.asarray(vals).reshape(ys, xs)  # f(x, y) = vals[x + xs*y]
        p.update(
            gb_neck_scale=integral["neckScale"], gb_neck_offset=integral["offset"], gb_neck_cut=integral["neckCut"]
        )
        index, weight = _neck_interpolation(offset_radius, integral["offset"])
        full = _full_neck_tables()
        ri = col["radindex"].astype(int)
        for name, table in (("getm0", full["m0"]), ("getd0", full["d0"])):  # the system's table, rebuilt per atom
            if not np.array_equal(tables[name][ri[None, :], ri[:, None]], neck_matrix(table, index, weight)):
                raise ValueError(f"{name}: the per-atom interpolation does not reproduce the force's table")
        out.update(gb_neck_index=index, gb_neck_weight=weight, gb_neck_m0_table=full["m0"], gb_neck_d0_table=full["d0"])

    # surface term: <factor>*(radius+<probe radius>)^2*(radius/B)^6
    sa_factor, _, rest = sa_expr.split(";")[0].partition("*(radius+")
    probe_radius, _, power = rest.partition(")")
    assert power == "^2*(radius/B)^6", sa_expr
    p["gb_sa_factor"], p["gb_probe_radius"] = float(sa_factor), float(probe_radius)
    out.update(
        gb_charge=charge,
        gb_offset_radius=offset_radius,
        gb_scaled_radius=scaled_radius,
    )


def _full_neck_tables() -> dict[str, np.ndarray]:
    """OpenMM's GBNeck tables ``m0`` and ``d0`` (21 x 21, nm units), from which every GBNeck2 force (GBn2, GB99dms)
    interpolates its per-system tables (``customgbforces.CustomAmberGBForceBase._createUniqueTable``).
    """
    from openmm.app.internal import customgbforces

    return {k: np.asarray(getattr(customgbforces, k), dtype=float).reshape(21, 21) for k in ("m0", "d0")}


def _neck_interpolation(offset_radius: np.ndarray, offset: float) -> tuple[np.ndarray, np.ndarray]:
    """Each atom's (index1, index2) (n, 2) int32 and (weight1, weight2) (n, 2) float64 into the 21 x 21 neck tables,
    as ``_createUniqueTable`` computes them from its radius (``or`` + the integral's offset), in the same arithmetic.
    """
    index, weight = np.zeros((len(offset_radius), 2), np.int32), np.zeros((len(offset_radius), 2))
    for i, r in enumerate(offset_radius.tolist()):
        position = (r + offset - 0.1) * 200
        if position <= 0:
            index[i], weight[i] = (0, 0), (1.0, 0.0)
        elif position >= 20:
            index[i], weight[i] = (20, 0), (1.0, 0.0)
        else:
            low = int(np.floor(position))
            weight1 = low + 1 - position
            index[i], weight[i] = (low, low + 1), (weight1, 1.0 - weight1)
    return index, weight


def _obc_tanh_coefficients(b_expr: str) -> tuple[float, float, float]:
    """(alpha, beta, gamma) of an OBC Born-radius expression ``...tanh(a*psi-b*psi^2+g*psi^3)...``: the polynomial
    in psi inside the tanh, split into its signed ``<coefficient>*psi[^power]`` terms (absent terms 0).
    """
    _, found, rest = b_expr.partition("tanh(")
    polynomial = rest.partition(")")[0]
    if not found or not polynomial:
        raise ValueError(f"Could not parse the Born radius expression: {b_expr}")
    by_power = {}
    for term in polynomial.replace("-", "+-").split("+"):
        if not term:
            continue
        coefficient, star, power = term.partition("*psi")
        if not star or power not in ("", "^2", "^3") or power in by_power:
            raise ValueError(f"Unexpected term {term!r} in the Born radius expression: {b_expr}")
        by_power[power] = float(coefficient)
    return by_power.get("", 0.0), -by_power.get("^2", 0.0), by_power.get("^3", 0.0)
