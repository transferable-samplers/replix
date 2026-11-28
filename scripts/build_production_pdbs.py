"""PDBs for one production batch file (sbatch/run_production.sh, at runtime). A batch file holds one system per line:
a chain of hyphenated three-letter residues, e.g. Ace-Ala-Lys-Nme, or two chains joined by "_" (a dimer,
Ace-Ala-Nme_Lys-Asp). Caps: Ace at the N end, Nme (N-methyl amide) or Nhe (plain amide, -NH2) at the C end; an
uncapped end is the charged terminus (tleap's N<res> / C<res> templates). Residues: the 20 standard ones, His (or Hie)
as HIE; no other protonation states. Names are case-insensitive. Built extended by tleap (ff99SBildn template, as
src/seq_to_pdb.py); dimers: chain B centred over chain A in x-y and stacked
GAP_A above it in z, checked to have no two atoms of different chains closer than MIN_SEP_A. Existing PDBs are kept
(written atomically, so concurrent batches never see a partial file). Batch composition, n_states and run length are
the allocator's (not checked here).
md-runner env (tleap on PATH):
usage: python build_production_pdbs.py BATCH_FILE PDB_DIR"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

GAP_A, MIN_SEP_A = 6.0, 4.5
N_CAPS, C_CAPS = {"ACE"}, {"NME", "NHE"}
CAPS = N_CAPS | C_CAPS
STANDARD = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
batch_file, pdb_dir = sys.argv[1:]
Path(pdb_dir).mkdir(parents=True, exist_ok=True)


def tleap_residues(chain: str) -> list[str]:
    """tleap residue names of one hyphenated chain: caps as given, charged termini where a cap is missing."""
    res = ["HIE" if r.upper() in ("HIS", "HIE") else r.upper() for r in chain.split("-")]
    assert all(r in STANDARD | CAPS | {"HIE"} for r in res), f"{chain!r}: not a standard residue or cap"
    assert not CAPS & set(res[1:-1]), f"{chain!r}: caps only at the ends"
    assert res[0] not in C_CAPS and res[-1] not in N_CAPS, f"{chain!r}: Ace starts a chain, Nme / Nhe end it"
    body = [r for r in res if r not in CAPS]
    assert body, f"{chain!r}: no residues between the caps"
    out = list(res)
    if res[0] not in N_CAPS:
        out[0] = "N" + out[0]
    if res[-1] not in C_CAPS:
        assert len(body) > 1 or res[0] in N_CAPS, f"{chain!r}: a lone residue with two charged termini"
        out[-1] = "C" + out[-1]
    return out


def tleap(script, d):
    open(f"{d}/in.leap", "w").write("source oldff/leaprc.ff99SBildn\n" + script + "quit\n")
    r = subprocess.run([shutil.which("tleap"), "-s", "-f", "in.leap"], cwd=d, capture_output=True, text=True)
    assert r.returncode == 0 and "FATAL" not in r.stdout, r.stdout[-2000:]


def coords(path):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])] for l in open(path) if l.startswith("ATOM")])


def build(system: str, path: str):
    chains = system.split("_")
    assert len(chains) in (1, 2), f"{system!r}: one or two chains"
    with tempfile.TemporaryDirectory() as d:
        seqs = "".join(
            f"{v} = sequence {{{' '.join(tleap_residues(c))}}}\n" for v, c in zip("ab", chains, strict=False)
        )
        if len(chains) == 1:
            tleap(seqs + "savepdb a output.pdb\n", d)
        else:
            tleap(seqs + "savepdb a a.pdb\nsavepdb b b.pdb\n", d)
            xa, xb = coords(f"{d}/a.pdb"), coords(f"{d}/b.pdb")
            shift = np.append(xa[:, :2].mean(0) - xb[:, :2].mean(0), xa[:, 2].max() - xb[:, 2].min() + GAP_A)
            sep = np.linalg.norm(xa[:, None] - (xb + shift)[None], axis=-1).min()
            assert sep > MIN_SEP_A, f"{system}: chains {sep:.2f} A apart"
            tleap(seqs + "translate b {%.4f %.4f %.4f}\nc = combine {a b}\nsavepdb c output.pdb\n" % tuple(shift), d)  # noqa: UP031
            assert np.allclose(coords(f"{d}/output.pdb"), np.concatenate([xa, xb + shift]), atol=2e-3)
        tmp = f"{path}.{os.uname().nodename}.{os.getpid()}.tmp"
        shutil.copyfile(f"{d}/output.pdb", tmp)
        Path(tmp).replace(path)


systems = open(batch_file).read().split()
assert systems, f"{batch_file}: empty"
for s in systems:
    path = f"{pdb_dir}/{s}.pdb"
    if not Path(path).exists():
        build(s, path)
    print(f"{s}: {sum(l.startswith(('ATOM', 'HETATM')) for l in open(path))} atoms", flush=True)
