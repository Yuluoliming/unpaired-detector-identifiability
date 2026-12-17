"""H5 checks for the QED-radiated quarkonium prior.

Reads the prior npz built by build_zprior_npz.py --qed and the old no-QED prior,
and reports, per resonance:
  * generated-level mass p1/p5/p50/p99;
  * fractions below m_PDG - 10 MeV and m_PDG - 50 MeV;
  * fraction of generated rows removed by the mass window;
  * the same quantities for the no-QED prior, and the difference.

Run:
  py -3.10 code/ml/zprior_qed_check.py \
      --qed work/zpriors/dimuon_zprior_qed.npz \
      --noqed work/zpriors/dimuon_zprior.npz \
      --qed-csv tmp/qed_full.csv \
      --noqed-csv work/zpriors/zwriter_v2.csv \
      --out results/ml/zprior_qed_check.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PDG = {"jpsi": 3.0969, "psi2s": 3.686097, "ups1s": 9.4603, "ups2s": 10.02326}
MASS_WINDOW = {"jpsi": (2.80, 3.40), "psi2s": (3.40, 4.00),
               "ups1s": (9.00, 9.90), "ups2s": (9.60, 10.40)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_source(path: Path, src: str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k.split("__")[1]: z[k].astype(np.float64)
                for k in z.files if k.startswith(f"{src}__")}


def raw_counts(path: Path | None) -> dict[str, dict[str, int]]:
    """Count generated rows and rows surviving the mass window, before any cap."""
    if path is None or not path.exists():
        return {}
    out: dict[str, dict[str, int]] = {}
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            s = r.get("source", "")
            if s not in MASS_WINDOW:
                continue
            try:
                m = float(r.get("m", "nan"))
            except ValueError:
                continue
            rec = out.setdefault(s, {"rows": 0, "in_window": 0})
            rec["rows"] += 1
            lo, hi = MASS_WINDOW[s]
            if np.isfinite(m) and lo <= m < hi:
                rec["in_window"] += 1
    return out


def describe(m: np.ndarray) -> dict:
    q = np.quantile(m, [0.01, 0.05, 0.5, 0.99])
    return {"n": int(m.size),
            "p1_GeV": float(q[0]), "p5_GeV": float(q[1]),
            "p50_GeV": float(q[2]), "p99_GeV": float(q[3])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qed", default=str(Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior_qed.npz"))
    ap.add_argument("--noqed", default=str(Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"))
    ap.add_argument("--qed-csv", default=str(ROOT / "tmp" / "qed_full.csv"))
    ap.add_argument("--noqed-csv", default=str(Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "zwriter_v2.csv"))
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "zprior_qed_check.json"))
    args = ap.parse_args()
    qed_path = Path(args.qed); no_path = Path(args.noqed)
    if not qed_path.exists():
        raise SystemExit(f"missing {qed_path}")
    qraw = raw_counts(Path(args.qed_csv) if args.qed_csv else None)
    nraw = raw_counts(Path(args.noqed_csv) if args.noqed_csv else None)
    sources = ("jpsi", "psi2s", "ups1s", "ups2s")
    out = {"inputs": {"qed_npz": str(qed_path), "qed_npz_sha256": sha256(qed_path),
                      "noqed_npz": str(no_path),
                      "noqed_npz_sha256": sha256(no_path) if no_path.exists() else None,
                      "qed_csv": str(args.qed_csv),
                      "qed_csv_sha256": sha256(Path(args.qed_csv)) if Path(args.qed_csv).exists() else None,
                      "generator": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/pythia/zprior_v3_qed.cc",
                      "settings": {"Onia:all(3S1)": "on", "HadronLevel:QED": "on",
                                   "decay": "forced to mu+ mu-", "n_events": 2_000_000,
                                   "per_resonance_cap": 300_000}},
           "regions": {}}
    for src in sources:
        q = load_source(qed_path, src)
        if not q:
            continue
        m = q["m"]
        pdg = PDG[src]
        row = {"qed": describe(m),
               "qed_fraction_below_pdg_minus_10MeV": float(np.mean(m < pdg - 0.010)),
               "qed_fraction_below_pdg_minus_50MeV": float(np.mean(m < pdg - 0.050)),
               "raw_rows": int(qraw.get(src, {}).get("rows", 0)) or None,
               "raw_rows_in_window": int(qraw.get(src, {}).get("in_window", 0)) or None,
               "mass_window": list(MASS_WINDOW[src])}
        if qraw.get(src):
            nwin = qraw[src]["in_window"]
            row["window_cut_fraction"] = float(1.0 - nwin / qraw[src]["rows"])
            row["cap_removed_fraction"] = float(1.0 - m.size / nwin) if nwin else None
        n = load_source(no_path, src) if no_path.exists() else {}
        if n:
            mn = n["m"]
            row["noqed"] = describe(mn)
            row["noqed_fraction_below_pdg_minus_10MeV"] = float(np.mean(mn < pdg - 0.010))
            row["noqed_fraction_below_pdg_minus_50MeV"] = float(np.mean(mn < pdg - 0.050))
            row["noqed_raw_rows"] = int(nraw.get(src, {}).get("rows", 0)) or None
            row["delta_p50_MeV"] = float((np.median(m) - np.median(mn)) * 1000.0)
            row["delta_p5_MeV"] = float((np.quantile(m, .05) - np.quantile(mn, .05)) * 1000.0)
        out["regions"][src] = row
        print(f"{src:6s} n={m.size:6d} p5={row['qed']['p5_GeV']:.4f} "
              f"p50={row['qed']['p50_GeV']:.4f} "
              f"<m0-50MeV={row['qed_fraction_below_pdg_minus_50MeV']*100:.2f}% "
              f"window_cut={row.get('window_cut_fraction', float('nan'))*100:.2f}%")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
