"""Plot the information-budget curve from results/ml/info_budget_curve.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"


def main() -> int:
    d = json.loads((OUT / "info_budget_curve.json").read_text(encoding="utf-8"))
    rows = [r for r in d["rows"] if r["n_pairs"] > 0]
    n = np.array([r["n_pairs"] for r in rows])
    s = np.array([r["rel_sigma_err"] for r in rows])
    se = np.array([r["rel_sigma_se"] for r in rows])
    tf = np.array([r["tail_err"] for r in rows])
    base_s = d["rows"][0]["rel_sigma_err"]
    base_t = d["rows"][0]["tail_err"]

    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=140)
    ax.errorbar(n, s * 100, yerr=se * 100, marker="o", ms=4.5, lw=1.5,
                capsize=2, color="#1f77b4", label=r"core width $|\Delta\sigma/\sigma|$")
    ax.errorbar(n, tf * 100, yerr=np.array([r["tail_se"] for r in rows]) * 100,
                marker="s", ms=4.5, lw=1.5, capsize=2, color="#d62728",
                label=r"tail fraction $|\Delta f_{\rm tail}|$")
    ax.axhline(base_s * 100, ls="--", lw=1.2, color="#1f77b4", alpha=0.7,
               label=f"no-pair baseline, width ({base_s*100:.1f}%)")
    ax.axhline(base_t * 100, ls=":", lw=1.2, color="#d62728", alpha=0.7,
               label=f"no-pair baseline, tail ({base_t*100:.1f}%)")
    for frac, lab in ((0.5, "half baseline"), (0.1, "1/10 baseline")):
        thr = base_s * frac
        ax.axhline(thr * 100, lw=0.8, color="grey", alpha=0.5)
        ax.annotate(lab, xy=(n[0], thr * 100), xytext=(4, 3),
                    textcoords="offset points", fontsize=7.5, color="grey")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of paired (truth, reco) events")
    ax.set_ylabel("response error  [%]")
    ax.set_title("Information budget: how many pairs to know a 32-parameter "
                 "detector response\n(synthetic ground truth; binned non-parametric "
                 "estimator replaced by 2 numbers per kinematic cell)", fontsize=9.5)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    out = OUT / "info_budget_curve.png"
    fig.savefig(out)
    print(f"wrote {out}")
    print(f"half-baseline at n_pairs = {d['n_pairs_for_half_baseline']}, "
          f"tenth-baseline at n_pairs = {d['n_pairs_for_tenth_baseline']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
