"""Assemble the Round 8 prior-arm summary from closures and fit reports."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
ETA = [0.0, 0.6, 1.2, 1.8, 2.4]
PT = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
REGIONS = ("jpsi", "psi2s", "ups1s")
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
def fit_slope(points):
    x = np.array([p[0] for p in points]); y = np.array([p[1] for p in points])
    w = np.array([1.0 / p[2] ** 2 for p in points]); W = w.sum()
    xm = (w * x).sum() / W; ym = (w * y).sum() / W
    sxx = (w * (x - xm) ** 2).sum(); sxy = (w * (x - xm) * (y - ym)).sum()
    slope = sxy / sxx
    resid = y - (ym + slope * (x - xm)); dof = max(len(x) - 2, 1)
    s2 = (w * resid ** 2).sum() / dof
    return float(slope), float(np.sqrt(s2 / sxx)), int(len(x))
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True, help="checkpoint tag, e.g. r8_noqed")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--command", default="")
    args = ap.parse_args()
    unc_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "closure_uncertainties.json"
    err = {}
    if unc_path.exists():
        u = json.loads(unc_path.read_text(encoding="utf-8"))
        err = {(r["region"], r["ieta"], r["ipt"]): r["total"] for r in u["rows"]}
    seeds = [int(s) for s in args.seeds.split(",")]
    rows = []
    for seed in seeds:
        tag_seed = f"{args.tag}_s{seed}"
        hist_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / f"{tag_seed}_closure" / "hist_validation.json"
        report_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / f"fit_report_{tag_seed}.json"
        ckpt_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / f"neural_response_{tag_seed}.pt"
        if not hist_path.exists() or not report_path.exists():
            print(f"skip seed {seed}: missing {hist_path.name} or {report_path.name}")
            continue
        d = json.loads(hist_path.read_text(encoding="utf-8"))
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        pts = []
        eta_rows = []
        for reg in REGIONS:
            for r in d["regions"][reg]["rows"]:
                e = float(err.get((reg, r["ieta"], r["ipt"]), 0.01))
                pts.append((0.5 * (ETA[r["ieta"]] + ETA[r["ieta"] + 1]),
                            float(np.log(r["ratio"])), e))
                if r["ieta"] == 3:
                    eta_rows.append({"region": reg, "ieta": r["ieta"], "ipt": r["ipt"],
                                     "ratio": float(r["ratio"]),
                                     "dev": float(abs(r["ratio"] - 1.0))})
        slope, slope_err, n = fit_slope(pts)
        o = d["overall_primary"]
        rows.append({
            "seed": seed, "checkpoint": str(ckpt_path.relative_to(ROOT)),
            "checkpoint_sha256": sha256(ckpt_path) if ckpt_path.exists() else None,
            "closure": str(hist_path.relative_to(ROOT)),
            "n_bins": int(o["n_bins"]), "n_pass": int(o["n_pass"]),
            "pass_fraction": float(o["pass_fraction"]),
            "per_region": {reg: {"n_bins": int(d["regions"][reg]["n_bins"]),
                                 "n_pass": int(d["regions"][reg]["n_pass"]),
                                 "median_ratio": float(d["regions"][reg]["median_ratio"])}
                            for reg in REGIONS},
            "eta_slope": {"n": n, "slope": slope, "slope_err": slope_err,
                          "percent_per_unit_eta": float((np.exp(slope) - 1) * 100)},
            "forward_rows": eta_rows,
            "forward_ratio_range": [float(min(x["ratio"] for x in eta_rows)),
                                    float(max(x["ratio"] for x in eta_rows))],
            "forward_dev_range": [float(min(x["dev"] for x in eta_rows)),
                                  float(max(x["dev"] for x in eta_rows))],
            "training_cells_used": int(rep.get("bins_used", 0)),
            "final_loss": float(rep.get("final_loss")),
            "rms_log_ratio": float(rep.get("rms_log_ratio")),
            "wall_s": float(rep.get("wall_s")),
            "steps": int(rep.get("steps")), "n_pairs": int(rep.get("n_pairs")),
        })
        print(f'seed {seed}: {o["n_pass"]}/{o["n_bins"]} slope {slope:+.4f}+/-{slope_err:.4f} '
              f'forward dev {rows[-1]["forward_dev_range"]}')
    if not rows:
        raise SystemExit("no complete seeds")
    out = {
        "tag": args.tag, "seeds": seeds,
        "command": args.command,
        "setting": "prior_rw, prior fiducial selection, drop out-of-grid, legacy reweighting grid",
        "delivery_config": {"w_mean": 200, "mean_limit_bc": 0.002, "steps": 700,
                            "n_pairs": 200000, "ftail": 0.06, "components": 2,
                            "sig_hi_a": 0.06, "sig_hi_bc": 0.01, "mu_err": 0.045},
        "rows": rows,
        "pass_median": float(np.median([r["n_pass"] for r in rows])),
        "eta_slope_median": float(np.median([r["eta_slope"]["slope"] for r in rows])),
        "eta_slope_err_median": float(np.median([r["eta_slope"]["slope_err"] for r in rows])),
        "forward_dev_worst": float(max(r["forward_dev_range"][1] for r in rows)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())