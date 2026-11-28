"""Production batches (scripts/production/run_production.sh input) from a sequence draw: a text file with one system per
line or a directory of CSVs with a `seq` column (e.g. mdset_draw_15_15_35_35/). A system is one chain N-RESIDUES-C with
one-letter residues, or two chains joined by "_" (a dimer, Ace-RCVV-Nme_-KD-Nhe): N is Ace or empty, C is Nme, Nhe or
empty, an empty end charged (Ace-RCVV-Nme, Ace-RCVV-Nhe, -RCVV- for a zwitterion). n_res and atoms are summed over the
chains. Every system in a batch has exactly the same n_states, and atom counts as close as possible.
Force fields: at each n_res, a --ff14sb-frac share of the systems (exact count, ranked by a stable hash of the system
name and --seed) is assigned to ff14sbonlysc, the rest to gb99dms; on top of that an overlap share, likewise drawn at
each n_res, also runs in the other force field: --overlap at n_res 1 falling linearly to --overlap-end at
--overlap-end-res residues (held there beyond). The long systems dominate the cost, so on systems.txt of 2026-10-30
(1-40 residues) 30% -> 0 at 35 costs 6.2% more compute than one force field each (-> 0 at 30 3.8%, -> 1% at 40 9.6%).
n_states = ceil(1.55 sqrt(atoms)), plus 1 with probability --p-plus, drawn from a stable hash of the system name and
--seed (so adding sequences never redraws the others). Systems are grouped by n_states and run length, sorted by padded
atoms (ATOM_MULTIPLE = 4) and cut into contiguous batches, each filled while n_systems x n_states x padded_atoms_max^2
<= a budget set by that padded size: --budget-small below --budget-split padded atoms, else --budget-large (production
protocol sweep on an L40S: up to 240 atoms throughput is mostly >= 0.95 of peak at 12-24M, with
shape-specific dips (m8 0.72 at 24M), and falls more often (to 0.56-0.84) at 36-48M; from 276 atoms it keeps rising to a
broad peak at ~36-65M, 24M giving ~0.88-0.95; 240-276 is unmeasured, so the split sits at 276), but a batch
always takes at least --min-runs systems when its group has them: a 20x20 dimer (~728 atoms, ~41 rungs, ~22M per run)
fits only 2 runs in 48M (0.88 of peak), while 3 (~65M) is at the peak.
Atom counts are exact tleap counts (AMBER residues, His as HIE): caps add Ace 6 / Nme 6 / Nhe 3, a charged N terminus
+2 H, a charged C terminus +1 O (OXT); checked against tleap PDBs.
Run length: <= 24 residues 12.5 ns with frames every 50 ps (12500 steps at 4 fs), else 25 ns with frames every 100 ps
(25000 steps), 250 frames per rung either way (the protocol's run lengths; frames 10x sparser than its 5 / 10 ps so
the production output fits on scratch: ~8 TB instead of ~58 TB). Phases: n_res up to each --phases bound, then the rest,
so the short systems can run
first (run_production.sh works through the phases in order). Systems are grouped by force field, phase and run length
as well as n_states, so a batch never mixes them.
Writes OUT_DIR/<ff>/phase<k>/batch_XXXXX.txt (one system per line, three-letter, e.g. Ace-Ala-...-Nme,
Ace-Ala-Nme_Lys-Asp) + batch_XXXXX.json sidecars, numbered per phase (OUT_DIR/<ff> is BATCH_DIR for run_production.sh
with FF=<ff>), and OUT_DIR/allocation.csv (one row per system and force field).
usage: python allocate_batches.py IN OUT_DIR [--phases 10 20] [--ff14sb-frac 0.35] [--overlap 0.3] [--overlap-end 0]
    [--overlap-end-res 35] [--p-plus 0.3] [--budget-small 24e6] [--budget-large 48e6] [--budget-split 276]
    [--min-runs 3] [--seed 0]
"""

import argparse
import csv
import glob
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

THREE = dict(
    A="Ala",
    R="Arg",
    N="Asn",
    D="Asp",
    C="Cys",
    Q="Gln",
    E="Glu",
    G="Gly",
    H="His",
    I="Ile",
    L="Leu",
    K="Lys",
    M="Met",
    F="Phe",
    P="Pro",
    S="Ser",
    T="Thr",
    W="Trp",
    Y="Tyr",
    V="Val",
)
ATOMS = dict(
    A=10,
    R=24,
    N=14,
    D=12,
    C=11,
    Q=17,
    E=15,
    G=7,
    H=17,
    I=19,
    L=19,
    K=22,
    M=17,
    F=20,
    P=14,
    S=11,
    T=14,
    W=24,
    Y=21,
    V=16,
)
CAP_ATOMS = dict(Ace=6, Nme=6, Nhe=3)
ATOM_MULTIPLE = 4  # replix.ATOM_MULTIPLE

p = argparse.ArgumentParser()
p.add_argument("in_path", help="text file, one system per line, or a directory of CSVs with a seq column")
p.add_argument("out_dir")
p.add_argument("--phases", type=int, nargs="*", default=[10, 20], help="upper n_res of each phase but the last")
p.add_argument("--ff14sb-frac", type=float, default=0.35, help="share of each n_res assigned to ff14sbonlysc")
p.add_argument("--overlap", type=float, default=0.3, help="share at n_res 1 also run in the other force field")
p.add_argument("--overlap-end", type=float, default=0.0, help="overlap share at --overlap-end-res")
p.add_argument("--overlap-end-res", type=float, default=35)
p.add_argument("--p-plus", type=float, default=0.3, help="probability of one rung over ceil(1.55 sqrt(atoms))")
p.add_argument(
    "--budget-small",
    type=float,
    default=24e6,
    help="max n_systems x n_states x padded_atoms^2 per batch, below --budget-split padded atoms",
)
p.add_argument("--budget-large", type=float, default=48e6, help="the same at or above --budget-split padded atoms")
p.add_argument("--budget-split", type=int, default=276)
p.add_argument("--min-runs", type=int, default=3, help="systems a batch may hold past its budget")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

FFS = ("ff14sbonlysc", "gb99dms")


def parse_chain(chain):
    """(three-letter name, residues, atoms) of one N-RESIDUES-C chain."""
    tok = chain.split("-")
    assert len(tok) == 3 and tok[0] in ("Ace", "") and tok[2] in ("Nme", "Nhe", ""), (
        f"{chain}: not Ace-XXX-Nme / Ace-XXX-Nhe / -XXX-"
    )
    n_cap, seq, c_cap = [t for t in tok[:1] if t], tok[1], [t for t in tok[2:] if t]
    assert seq and set(seq) <= set(THREE), f"{chain}: non-standard residue"
    assert n_cap or c_cap or len(seq) > 1, f"{chain}: a lone residue with two charged termini"
    atoms = sum(ATOMS[c] for c in seq) + (CAP_ATOMS[n_cap[0]] if n_cap else 2) + (CAP_ATOMS[c_cap[0]] if c_cap else 1)
    return "-".join([*n_cap, *(THREE[c] for c in seq), *c_cap]), len(seq), atoms


if Path(a.in_path).is_dir():
    entries = [
        (row["seq"], Path(path).name)
        for path in sorted(glob.glob(f"{a.in_path}/*.csv"))
        for row in csv.DictReader(open(path))
    ]
else:
    entries = [(line.strip(), Path(a.in_path).name) for line in open(a.in_path) if line.strip()]
seqs = {}  # system name -> (seq as given, source file, residues, atoms)
for given, src in entries:
    chains = [parse_chain(c) for c in given.split("_")]
    assert len(chains) <= 2, f"{given}: more than two chains"
    name = "_".join(c[0] for c in chains)
    assert name not in seqs, f"{name}: in both {seqs[name][1]} and {src}"
    seqs[name] = (given, src, sum(c[1] for c in chains), sum(c[2] for c in chains))


def overlap(n_res):
    return a.overlap + (a.overlap_end - a.overlap) * min(1, (n_res - 1) / (a.overlap_end_res - 1))


# force fields: exact shares at each n_res, ranked by stable hashes of the name
by_len = defaultdict(list)
for name, (_, _, n_res, _) in seqs.items():
    by_len[n_res].append(name)
ffs = {}  # system name -> force fields it runs in
for n_res, names in by_len.items():
    rank = lambda tag: sorted(names, key=lambda nm: random.Random(f"{a.seed}:{tag}:{nm}").random())  # noqa: B023
    ff14 = set(rank("ff")[: round(a.ff14sb_frac * len(names))])
    both = set(rank("overlap")[: round(overlap(n_res) * len(names))])
    for nm in names:
        ffs[nm] = FFS if nm in both else (FFS[0],) if nm in ff14 else (FFS[1],)

systems = []
for name, (given, src, n_res, atoms) in seqs.items():
    n_base = math.ceil(1.55 * math.sqrt(atoms))
    plus = random.Random(f"{a.seed}:{name}").random() < a.p_plus
    pad = -(-atoms // ATOM_MULTIPLE) * ATOM_MULTIPLE
    time_ns, frame_interval = (12.5, 12500) if n_res <= 24 else (25.0, 25000)
    phase = 1 + sum(n_res > ph for ph in sorted(a.phases))
    for ff in ffs[name]:
        systems.append(
            dict(
                ff=ff,
                system=name,
                seq=given,
                source=src,
                n_res=n_res,
                atoms=atoms,
                atoms_padded=pad,
                n_base=n_base,
                n_states=n_base + plus,
                time_ns=time_ns,
                frame_interval=frame_interval,
                overlap=len(ffs[name]) == 2,
                phase=phase,
            )
        )

groups = defaultdict(list)
for s in systems:
    groups[s["ff"], s["phase"], s["n_states"], s["time_ns"]].append(s)


def budget(atoms_padded):
    return a.budget_small if atoms_padded < a.budget_split else a.budget_large


batches = []
for (_, _, n, _), g in sorted(groups.items()):
    cur = []
    for s in sorted(g, key=lambda s: (s["atoms_padded"], s["atoms"], s["system"])):
        # sorted ascending, so the newcomer sets the batch's padded size
        if len(cur) >= a.min_runs and (len(cur) + 1) * n * s["atoms_padded"] ** 2 > budget(s["atoms_padded"]):
            batches.append(cur)
            cur = []
        cur.append(s)
    batches.append(cur)

assert not glob.glob(f"{a.out_dir}/*/*/batch_*"), f"{a.out_dir} already holds batches"
width = max(5, len(str(len(batches) - 1)))
idx = defaultdict(int)  # numbered per force field and phase
for b in batches:
    ff, phase = b[0]["ff"], b[0]["phase"]
    i = idx[ff, phase]
    idx[ff, phase] += 1
    Path(f"{a.out_dir}/{ff}/phase{phase}").mkdir(parents=True, exist_ok=True)
    stem = f"{a.out_dir}/{ff}/phase{phase}/batch_{i:0{width}d}"
    open(f"{stem}.txt", "w").write("".join(s["system"] + "\n" for s in b))
    open(f"{stem}.json", "w").write(
        f'{{"n_states": {b[0]["n_states"]}, "time_ns": {b[0]["time_ns"]}, '
        f'"frame_interval": {b[0]["frame_interval"]}}}\n'
    )
    for s in b:
        s["batch"] = i
with open(f"{a.out_dir}/allocation.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["batch", *(k for k in systems[0] if k != "batch")])
    w.writeheader()
    w.writerows(sorted(systems, key=lambda s: (s["ff"], s["phase"], s["batch"], s["atoms"])))

# summary: padding waste = batch cost (all at the largest padded size) over the cost at each system's own size
cost = sum(len(b) * b[0]["n_states"] * b[-1]["atoms_padded"] ** 2 for b in batches)
own = sum(s["n_states"] * s["atoms_padded"] ** 2 for s in systems)
sizes = [len(b) for b in batches]
spread = [b[-1]["atoms_padded"] / b[0]["atoms_padded"] - 1 for b in batches]
single = sum(s["n_states"] * s["atoms_padded"] ** 2 * s["time_ns"] for s in systems if s["ff"] == ffs[s["system"]][-1])
extra = sum(s["n_states"] * s["atoms_padded"] ** 2 * s["time_ns"] for s in systems) / single - 1
print(
    f"{len(systems)} runs ({len(seqs)} unique seqs), {len(batches)} batches, "
    f"{sum(s['n_states'] > s['n_base'] for s in systems)} with +1 rung"
)
for ff in FFS:
    print(
        f"{ff}: {sum(s['ff'] == ff for s in systems)} runs, batches per phase "
        f"{[idx[ff, ph] for ph in range(1, len(a.phases) + 2)]}"
    )
print(
    f"overlap: {sum(len(f) == 2 for f in ffs.values())} seqs in both force fields, "
    f"+{100 * extra:.1f}% compute (replicas x padded atoms^2 x ns) over one force field each"
)
print(
    f"systems/batch: min {min(sizes)}, median {statistics.median(sizes)}, max {max(sizes)}; "
    f"padded-atom spread in a batch: median {100 * statistics.median(spread):.1f}%, max {100 * max(spread):.1f}%"
)
print(
    f"padding overhead {100 * (cost / own - 1):.2f}%; under-filled batches (< 50% of budget): "
    f"{sum(len(b) * b[0]['n_states'] * b[-1]['atoms_padded'] ** 2 < budget(b[-1]['atoms_padded']) / 2 for b in batches)}"  # noqa: E501
)
print(f"{'ff':>12} {'phase':>5} {'n_states':>8} {'time_ns':>8} {'batches':>8} {'systems':>8} {'atoms':>10}")
for (ff, ph, n, t), g in sorted(groups.items()):
    nb = sum((b[0]["ff"], b[0]["phase"], b[0]["n_states"], b[0]["time_ns"]) == (ff, ph, n, t) for b in batches)
    print(
        f"{ff:>12} {ph:>5} {n:>8} {t:>8} {nb:>8} {len(g):>8} {min(s['atoms'] for s in g):>4}-{max(s['atoms'] for s in g)}"  # noqa: E501
    )
