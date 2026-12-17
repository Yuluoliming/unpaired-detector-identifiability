"""Load the Pythia z-space truth prior and check its fidelity against real data.

WHY THIS EXISTS
---------------
The z<->x transport design (docs/ml/02_zx_transport_design.md) makes the Pythia
prior a NEW systematic: if the prior's pT/y spectrum is wrong, a distributional
fit will absorb that error into the response model and still look self-consistent.
This module is the guard: it loads the prior, reports its yields, and compares its
shapes with the observed signal regions so the prior's fidelity is a measured
quantity rather than an assumption.

Usage
  python code/ml/zprior.py --build          # CSV -> npz (once)
  python code/ml/zprior.py --summary        # yields + shape diagnostics
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

RAW = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "zwriter_raw.csv"
NPZ = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"
DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1",
        "pt2", "eta2", "phi2", "q2")
OBS_WINDOW = {"jpsi": (2.85, 3.35), "psi2s": (3.45, 3.95),
              "ups1s": (9.16, 9.76), "z": (80.0, 102.0)}


def build() -> int:
    if not RAW.exists():
        print(f"missing {RAW}; run work/run_zspace_prior.sh first", file=sys.stderr)
        return 1
    by_src: dict[str, list[list[float]]] = {}
    with RAW.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            src = row["source"]
            by_src.setdefault(src, []).append(
                [float(row[c]) for c in COLS])
    arrays = {}
    for src, rows in by_src.items():
        a = np.asarray(rows, dtype=np.float64)
        for i, c in enumerate(COLS):
            arrays[f"{src}__{c}"] = a[:, i]
        print(f"  {src:7s} {a.shape[0]:8d} pairs")
    NPZ.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(NPZ, **arrays)
    print(f"wrote {NPZ}")
    return 0


def load(region: str) -> dict | None:
    if not NPZ.exists():
        return None
    with np.load(NPZ) as z:
        keys = [k for k in z.files if k.startswith(f"{region}__")]
        if not keys:
            return None
        return {k.split("__")[1]: z[k] for k in keys}


def observed_pairs(region: str, cap: int = 400_000,
                   nmuon_max: int | None = None) -> dict:
    """Pair-level (pt, y) of the real data inside the resonance window.

    nmuon_max=2 keeps only two-muon events. The resonance windows are otherwise
    dominated by random pairs from high-multiplicity events: in the J/psi window
    the raw median pair pT is 26 GeV (combinatorial) versus 2.4 GeV in the Pythia
    prior, which makes any prior-vs-data KS meaningless. Restricting to nMuon == 2
    is the cheapest way to see the actual signal kinematics.
    """
    lo, hi = OBS_WINDOW[region]
    pts, ys = [], []
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= lo) & (m <= hi)
            if nmuon_max is not None:
                sel = sel & (z["nMuon"] == nmuon_max)
            if not sel.any():
                continue
            pts.append(z["pt"][sel].astype(np.float64))
            ys.append(z["y"][sel].astype(np.float64))
            tot += int(sel.sum())
        if tot >= cap:
            break
    return {"pt": np.concatenate(pts), "y": np.concatenate(ys)}


def ks(a, b):
    a = np.sort(np.asarray(a, np.float64))
    b = np.sort(np.asarray(b, np.float64))
    if a.size < 10 or b.size < 10:
        return float("nan")
    grid = np.unique(np.concatenate([a, b]))
    ca = np.searchsorted(a, grid, side="right") / a.size
    cb = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(ca - cb)))


def summary() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{'region':7s} {'z pairs':>8s} {'data(all)':>10s} {'data(nMu=2)':>12s} "
          f"{'KS_pT all':>10s} {'KS_pT nMu2':>11s} {'z med pT':>9s} "
          f"{'d med pT':>9s} {'d2 med pT':>10s}")
    for region in ("jpsi", "psi2s", "ups1s", "z"):
        zp = load(region)
        if zp is None:
            print(f"{region:7s}  (no prior)")
            continue
        dp = observed_pairs(region)
        d2 = observed_pairs(region, nmuon_max=2)
        k_pt = ks(zp["pt"], dp["pt"])
        k2 = ks(zp["pt"], d2["pt"])
        rows.append({"region": region, "n_z": int(zp["pt"].size),
                     "n_data_all": int(dp["pt"].size),
                     "n_data_nmu2": int(d2["pt"].size),
                     "ks_pt_all": k_pt, "ks_pt_nmu2": k2,
                     "ks_y_nmu2": ks(zp["y"], d2["y"]),
                     "z_median_pt": float(np.median(zp["pt"])),
                     "data_median_pt_all": float(np.median(dp["pt"])),
                     "data_median_pt_nmu2": float(np.median(d2["pt"]))})
        print(f"{region:7s} {zp['pt'].size:8d} {dp['pt'].size:10d} "
              f"{d2['pt'].size:12d} {k_pt:10.4f} {k2:11.4f} "
              f"{np.median(zp['pt']):9.3f} {np.median(dp['pt']):9.3f} "
              f"{np.median(d2['pt']):10.3f}")

    print("\nINTERPRETATION")
    print("  KS ~ 0 means the Pythia prior reproduces the observed pair spectrum;")
    print("  KS ~ 1 means a distributional fit would absorb the prior's error into")
    print("  the response model. The observed sample still contains combinatorial")
    print("  background, which inflates KS, so these numbers are an UPPER BOUND on")
    print("  the prior's true disagreement.")
    (OUT / "zprior_summary.json").write_text(json.dumps({
        "source_csv": str(RAW), "npz": str(NPZ),
        "note": "data side contains combinatorial background; KS is an upper bound",
        "rows": rows}, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT/'zprior_summary.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.build:
        return build()
    return summary()


if __name__ == "__main__":
    raise SystemExit(main())
