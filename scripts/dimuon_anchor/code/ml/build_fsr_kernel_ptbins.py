"""Build the pT-binned variant FSR kernel from the production QED prior."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
def load(path: Path, src: str) -> dict:
    with np.load(path) as z:
        return {k.split("__")[1]: z[k].astype(np.float64)
                for k in z.files if k.startswith(f"{src}__")}
def load_csv(path: Path) -> dict:
    import pandas as pd
    cols = ["source", "pt", "pstar_pre", "pstar_post1", "pstar_post2"]
    df = pd.read_csv(path, usecols=cols)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=cols)
    out = {}
    for src, g in df.groupby("source", sort=False):
        out[src] = {c: g[c].to_numpy(dtype=np.float64) for c in cols[1:]}
    return out


def table(x: np.ndarray, qgrid: np.ndarray) -> list:
    x = np.clip(x[np.isfinite(x)], 1e-6, 1.0)
    qv = np.quantile(x, qgrid)
    qv[-1] = max(qv[-1], 1.0)
    return qv.tolist()
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--npz", default=str(Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior_qed.npz"))
    ap.add_argument("--csv", default=None,
                    help="raw zprior_v3_qed CSV; when given build from ALL generated "
                         "events (no mass-window cut), the unbiased production sample")
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_kernel_round8_variant.json"))
    ap.add_argument("--nq", type=int, default=2001)
    args = ap.parse_args()
    path = Path(args.npz)
    if args.csv:
        path = Path(args.csv)
    if not path.exists():
        raise SystemExit(f"missing {path}")
    qgrid = np.linspace(0.0, 1.0, args.nq)
    csv_data = load_csv(path) if args.csv else None
    out = {"input": str(path), "sha256": sha256(path),
           "generator": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/pythia/zprior_v3_qed.cc",
           "sample": ("all generated events (mass window not applied)" if args.csv
                      else "mass-windowed QED prior") + "; pT bins are the production pair pT bins",
           "definition": "x = pstar_post / pstar_pre in the onium rest frame; two muons per event",
           "regions": {}}
    for src in ("jpsi", "psi2s", "ups1s", "ups2s"):
        d = csv_data.get(src) if csv_data is not None else load(path, src)
        if not d:
            continue
        pre = d["pstar_pre"]
        x1 = np.where(pre > 0, d["pstar_post1"] / pre, 1.0)
        x2 = np.where(pre > 0, d["pstar_post2"] / pre, 1.0)
        pt = d["pt"]
        edges = np.quantile(pt, [0.0, 1 / 3, 2 / 3, 1.0])
        bins = []
        for i in range(3):
            lo, hi = float(edges[i]), float(edges[i + 1])
            sel = (pt >= lo) & ((pt < hi) if i < 2 else (pt <= hi))
            xi = np.concatenate([x1[sel], x2[sel]])
            bins.append({"pt_range_GeV": [lo, hi],
                         "n_events": int(sel.sum()), "n_muons": int(xi.size),
                         "quantile_grid": qgrid.tolist(), "x": table(xi, qgrid)})
        x = np.concatenate([x1, x2])
        out["regions"][src] = {
            "n_events": int(pre.size), "n_muons": int(x.size),
            "pre_pstar_median_GeV": float(np.median(pre)),
            "quantile_grid": qgrid.tolist(), "x": table(x, qgrid),
            "pt_bins": bins,
        }
        print(f"{src:6s} p5={np.quantile(x[np.isfinite(x)],.05):.4f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())