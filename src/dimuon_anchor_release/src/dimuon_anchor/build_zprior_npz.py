"""Merge the physics-prior CSVs into the z-space training file.

Sources
    mg5_pythia_z.csv : Z from Madgraph5 (matrix element) showered by Pythia 8
    zwriter_v2.csv   : J/psi, psi(2S), Upsilon(1S), Upsilon(2S) from Pythia 8.3
                       dedicated production (`Onia:all(3S1)`)

Output: work/zpriors/dimuon_zprior.npz, keys "<source>__<column>", the format
`src/dimuon_anchor/zprior.py` already reads.

Every sample is validated before being accepted: the invariant mass peak must sit
at the PDG value within the generator's own resolution, otherwise the row is
rejected and counted. A prior that silently contains the wrong particle would
poison every downstream result.

Run:  python code/mc/build_zprior_npz.py
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from dimuon_anchor.paths import (REPO_ROOT as ROOT, DATA as DATA_ROOT, OUT as OUT_ROOT, MODELS, PAPER_NUMBERS)
ZP = DATA_ROOT / "zpriors"
OUT = ZP / "dimuon_zprior.npz"
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1",
        "pt2", "eta2", "phi2", "q2")
# Extra columns written by zprior_v3_qed.cc.  They are stored as additional
# "<source>__<column>" keys so the FSR kernel can be built from the same file;
# the default builder ignores them and readers pick columns by name.
QED_EXTRA = ("pstar_pre", "pstar_post1", "pstar_post2", "e_gamma", "n_gamma")
QED_COLS = COLS + QED_EXTRA
PDG = {"jpsi": 3.0969, "psi2s": 3.686097, "ups1s": 9.4603,
       "ups2s": 10.02326, "z": 91.1876}
# accept a sample whose median mass is within 0.5% of PDG
TOL = 0.005
# Per-source mass windows. MG5's `p p > z > mu+ mu-` only had a LOWER cut
# (mmll >= 50), so the Z propagator tail produced a few events up to ~670 GeV;
# with them in the sample the truth mass deviation reached 577 GeV and training
# on the prior collapsed the closure to 1/36. Every sample is now windowed.
MASS_WINDOW = {"z": (60.0, 120.0), "jpsi": (2.80, 3.40),
               "psi2s": (3.40, 4.00), "ups1s": (9.00, 9.90),
               "ups2s": (9.60, 10.40)}
SOURCES = {
    "mg5_pythia_z.csv": {"z"},
    "zwriter_v2.csv": {"jpsi", "psi2s", "ups1s", "ups2s"},
}


def read_csv(path: Path, allowed: set[str], cols=COLS):
    rows: dict[str, list[list[float]]] = {s: [] for s in allowed}
    bad = 0
    out_of_window = 0
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            src = r.get("source", "")
            if src not in allowed:
                bad += 1
                continue
            try:
                vals = [float(r[c]) for c in cols]
            except (TypeError, ValueError):
                bad += 1
                continue
            lo, hi = MASS_WINDOW.get(src, (-np.inf, np.inf))
            if not (lo <= vals[0] <= hi):
                out_of_window += 1
                continue
            rows[src].append(vals)
    return ({k: np.asarray(v, dtype=np.float64) for k, v in rows.items() if v},
            bad, out_of_window)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="output npz (default: work/zpriors/dimuon_zprior.npz, "
                         "or work/zpriors/dimuon_zprior_qed.npz with --qed)")
    ap.add_argument("--qed", action="store_true",
                    help="build the QED-radiated quarkonium prior from a "
                         "zprior_v3_qed.cc CSV; the default two-source build is unchanged")
    ap.add_argument("--input", default=None,
                    help="CSV path for --qed (required there); ignored otherwise")
    ap.add_argument("--cap", default=None,
                    help="comma-separated source=count caps, e.g. jpsi=300000,psi2s=270805; "
                         "applied after the mass window with a fixed seed")
    args = ap.parse_args()
    if args.qed:
        if not args.input:
            ap.error("--qed requires --input")
        input_path = Path(args.input)
        sources = {input_path.name: {"jpsi", "psi2s", "ups1s", "ups2s"}}
        cols = QED_COLS
        out_path = Path(args.out) if args.out else ZP / "dimuon_zprior_qed.npz"
        report_path = ZP / "zprior_qed_build_report.json"
    else:
        input_path = None
        sources = SOURCES
        cols = COLS
        out_path = Path(args.out) if args.out else OUT
        report_path = ZP / "zprior_build_report.json"
    merged: dict[str, np.ndarray] = {}
    report = {"sources": {}, "rejected_rows": 0, "validation": {}}
    caps = {}
    if args.cap:
        for item in args.cap.split(","):
            name, _, value = item.partition("=")
            if not name or not value:
                ap.error("--cap entries must look like source=count")
            caps[name.strip()] = int(value)
    for name, allowed in sources.items():
        p = input_path if input_path is not None else ZP / name
        if not p.exists():
            print(f"  missing {p}")
            continue
        data, bad, oow = read_csv(p, allowed, cols)
        report["rejected_rows"] += bad
        report.setdefault("cut_by_mass_window", {})[name] = oow
        for src, arr in data.items():
            if src in merged:
                # Z is produced by the MG5 chain; keep that one, drop duplicates
                print(f"  {src}: already present, keeping the first source")
                continue
            merged[src] = arr
            report["sources"][src] = {"file": name, "n": int(arr.shape[0]),
                                      "rejected_in_file": bad,
                                      "cut_by_mass_window": oow}
        print(f"  {name}: " + ", ".join(f"{k}={v.shape[0]:,}"
                                        for k, v in data.items()))

    if caps:
        rng = np.random.default_rng(20261107)
        report["caps"] = {}
        for src in sorted(merged):
            cap = caps.get(src)
            if cap is None or merged[src].shape[0] <= cap:
                continue
            idx = np.sort(rng.choice(merged[src].shape[0], size=cap, replace=False))
            before = merged[src].shape[0]
            merged[src] = merged[src][idx]
            report["caps"][src] = {"before": int(before), "after": int(cap)}
            print(f"  cap {src}: {before:,} -> {cap:,}")

    print("\n  validation (median mass vs PDG):")
    ok_all = True
    for src, arr in merged.items():
        med = float(np.median(arr[:, 0]))
        rel = med / PDG[src] - 1.0
        ok = abs(rel) <= TOL
        ok_all &= ok
        report["validation"][src] = {"median_m": med, "pdg": PDG[src],
                                     "rel_dev": rel, "accepted": ok}
        print(f"    {src:7s} n={arr.shape[0]:>7,}  median {med:9.4f}  "
              f"PDG {PDG[src]:9.4f}  rel {rel:+.2e}  "
              f"{'OK' if ok else 'REJECTED'}")

    if not ok_all:
        print("\n  a sample failed validation; not writing the npz")
        report_path.write_text(
            json.dumps(report, indent=1), encoding="utf-8")
        return 1

    arrays = {}
    for src, arr in merged.items():
        for i, c in enumerate(cols):
            arrays[f"{src}__{c}"] = arr[:, i]
    np.savez_compressed(out_path, **arrays)
    report["output"] = str(out_path)
    report["columns"] = list(cols)
    report["total_pairs"] = int(sum(a.shape[0] for a in merged.values()))
    report_path.write_text(
        json.dumps(report, indent=1), encoding="utf-8")
    print(f"\n  wrote {out_path}  ({report['total_pairs']:,} pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
