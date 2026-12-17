"""Build the single-muon FSR kernel from the QED prior (H7 step 1).

Input: work/zpriors/dimuon_zprior_qed.npz, produced by
build_zprior_npz.py --qed from zprior_v3_qed.cc.  For each resonance the
kernel is the empirical distribution of

    x = pstar_post / pstar_pre

over both muons of every event.  The table is stored as a quantile grid so a
consumer can inverse-CDF sample without carrying the full arrays.

The script also tests the physical expectation that x does not depend on the
pair pT: events are split into three equal-count pT bins and the median and p5
are compared (with a bootstrap standard error on p5).

Run:
  py -3.10 code/ml/build_fsr_kernel.py \
      --npz work/zpriors/dimuon_zprior_qed.npz \
      --out results/ml/fsr_kernel.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path, src: str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k.split("__")[1]: z[k].astype(np.float64)
                for k in z.files if k.startswith(f"{src}__")}


def load_csv(path: Path) -> dict[str, dict[str, np.ndarray]]:
    import pandas as pd
    cols = ["source", "pt", "pstar_pre", "pstar_post1", "pstar_post2"]
    df = pd.read_csv(path, usecols=cols)
    # a copy taken while the generator is still appending can end in a
    # truncated row; drop any non-finite row rather than letting one NaN
    # poison every quantile of the region
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    out = {}
    for src, g in df.groupby("source", sort=False):
        out[src] = {c: g[c].to_numpy(dtype=np.float64) for c in cols[1:]}
    return out


def p5_ci(x: np.ndarray, rng, n_boot: int = 200) -> tuple[float, float]:
    vals = []
    for _ in range(n_boot):
        take = rng.integers(0, x.size, x.size)
        vals.append(np.quantile(x[take], 0.05))
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=str(Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior_qed.npz"))
    ap.add_argument("--csv", default=None,
                    help="raw zprior_v3_qed CSV; when given, build from ALL generated "
                         "events (no mass-window cut), which is the unbiased FSR kernel")
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_kernel.json"))
    ap.add_argument("--nq", type=int, default=2001, help="size of the quantile grid")
    ap.add_argument("--seed", type=int, default=20261107)
    args = ap.parse_args()
    path = Path(args.npz)
    if not path.exists():
        raise SystemExit(f"missing {path}")
    rng = np.random.default_rng(args.seed)
    qgrid = np.linspace(0.0, 1.0, args.nq)
    csv_data = load_csv(Path(args.csv)) if args.csv else None
    out = {"input": str(path), "sha256": sha256(path),
           "raw_csv": str(args.csv) if args.csv else None,
           "raw_csv_sha256": sha256(Path(args.csv)) if args.csv else None,
           "sample": "all generated events (mass window not applied)" if args.csv
                     else "mass-windowed prior npz",
           "definition": "x = pstar_post / pstar_pre in the onium rest frame; "
                         "two muons per event, concatenated",
           "generator": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/pythia/zprior_v3_qed.cc", "regions": {}}
    for src in ("jpsi", "psi2s", "ups1s", "ups2s"):
        d = csv_data.get(src) if csv_data is not None else load(path, src)
        if not d:
            continue
        pre = d["pstar_pre"]
        x1 = np.where(pre > 0, d["pstar_post1"] / pre, 1.0)
        x2 = np.where(pre > 0, d["pstar_post2"] / pre, 1.0)
        x = np.concatenate([x1, x2])
        bad = int(np.sum(~np.isfinite(x)))
        x = np.clip(x[np.isfinite(x)], 1e-6, 1.0)
        qv = np.quantile(x, qgrid)
        qv[-1] = max(qv[-1], 1.0)
        # three equal-count pair-pT bins
        pt = d["pt"]
        edges = np.quantile(pt, [0.0, 1 / 3, 2 / 3, 1.0])
        bins = []
        for i in range(3):
            lo, hi = edges[i], edges[i + 1]
            sel = (pt >= lo) & ((pt < hi) if i < 2 else (pt <= hi))
            xi = np.concatenate([x1[sel], x2[sel]])
            if xi.size < 10:
                continue
            loc = float(np.median(xi)); p5 = float(np.quantile(xi, 0.05))
            lo5, hi5 = p5_ci(xi, rng)
            bins.append({"bin": i, "pt_range_GeV": [float(lo), float(hi)],
                         "n_muons": int(xi.size),
                         "median": loc, "p5": p5,
                         "p5_ci95": [lo5, hi5]})
        p5s = [b["p5"] for b in bins]
        meds = [b["median"] for b in bins]
        out["regions"][src] = {
            "n_events": int(pre.size), "n_muons": int(x.size),
            "invalid_x": bad,
            "pre_pstar_median_GeV": float(np.median(pre)),
            "quantile_grid": qgrid.tolist(),
            "x": qv.tolist(),
            "independence": {
                "bins": bins,
                "median_range": [min(meds), max(meds)] if meds else None,
                "p5_range": [min(p5s), max(p5s)] if p5s else None,
                "p5_cis_overlap": bool(p5s and max(b["p5_ci95"][0] for b in bins)
                                       <= min(b["p5_ci95"][1] for b in bins)),
            },
        }
        print(f"{src:6s} events={pre.size:6d} muons={x.size:7d} "
              f"x p1={np.quantile(x, .01):.4f} p5={np.quantile(x, .05):.4f} "
              f"p50={np.median(x):.4f} p5 bins={[round(v,4) for v in p5s]}")
    # A constant kernel is useful for the H7 bit-identity unit test.
    out["constant_one"] = {"quantile_grid": [0.0, 1.0], "x": [1.0, 1.0]}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
