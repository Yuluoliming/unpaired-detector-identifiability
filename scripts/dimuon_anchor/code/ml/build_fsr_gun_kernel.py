"""Build the pT-independent nominal FSR kernel from the particle gun."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv", default=str(Path(r"D:\otus_program_data\dimuon_anchor\fsr_qed_generator_samples\fsr_gun_full4.csv")))
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_kernel_round8_nominal.json"))
    ap.add_argument("--nq", type=int, default=2001)
    args = ap.parse_args()
    path = Path(args.csv)
    if not path.exists():
        raise SystemExit(f"missing {path}")
    df = pd.read_csv(path, usecols=["source", "pt_in", "x1", "x2", "pstar_pre1"])
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    qgrid = np.linspace(0.0, 1.0, args.nq)
    out = {"input": str(path), "sha256": sha256(path),
           "generator": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/pythia/fsr_gun.cc",
           "sample": "isolated onium gun, pT = 2, 10, 30 GeV, y = 0, 200000 decays per point",
           "definition": "x = pstar_post / pstar_pre in the onium rest frame; two muons per event, concatenated",
           "regions": {}}
    for src, g in df.groupby("source", sort=False):
        x = np.concatenate([g.x1.to_numpy(float), g.x2.to_numpy(float)])
        x = np.clip(x[np.isfinite(x)], 1e-6, 1.0)
        qv = np.quantile(x, qgrid)
        qv[-1] = max(qv[-1], 1.0)
        pts = []
        for pt, h in g.groupby("pt_in", sort=True):
            xh = np.concatenate([h.x1.to_numpy(float), h.x2.to_numpy(float)])
            pts.append({"pt_in_GeV": float(pt), "n_muons": int(xh.size),
                        "p1": float(np.quantile(xh, 0.01)),
                        "p5": float(np.quantile(xh, 0.05)),
                        "p50": float(np.median(xh))})
        out["regions"][src] = {
            "n_events": int(len(g)), "n_muons": int(x.size),
            "pre_pstar_median_GeV": float(np.median(g.pstar_pre1.to_numpy(float))),
            "quantile_grid": qgrid.tolist(), "x": qv.tolist(),
            "pt_points": pts,
        }
        print(f"{src:6s} events={len(g):6d} p1={np.quantile(x,.01):.4f} p5={np.quantile(x,.05):.4f} p50={np.median(x):.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())