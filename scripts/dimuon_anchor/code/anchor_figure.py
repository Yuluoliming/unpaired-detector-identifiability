"""Money plot: relative dimuon mass resolution sigma_m/m vs |eta|, all resonances.

Reads results/anchoring/summary.json (produced by code/measure_anchor.py) and
writes results/anchoring/sigma_rel_vs_eta.png plus a tidy CSV.

The physics claim being visualised:
  sigma_m / m depends on pair |eta| and only weakly on the resonance mass.
If the curves collapse, the measurement is self-consistent across a factor ~30
in mass, and the Upsilon points (never used in any fit) are an out-of-sample
prediction test.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring"

# only slices with a decent signal region and plausible background modelling
MIN_N = 20_000
STYLE = {
    "jpsi":  dict(label=r"$J/\psi$ (3.10 GeV)", color="#1f77b4", marker="o"),
    "psi2s": dict(label=r"$\psi(2S)$ (3.69 GeV)", color="#2ca02c", marker="s"),
    "ups1s": dict(label=r"$\Upsilon(1S)$ (9.46 GeV)", color="#d62728", marker="^"),
    "ups2s": dict(label=r"$\Upsilon(2S)$ (10.02 GeV)", color="#9467bd", marker="v"),
    "z":     dict(label=r"$Z$ (91.19 GeV)", color="#8c564b", marker="D"),
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    p = RES / "summary.json"
    if not p.exists():
        print(f"missing {p}; run code/measure_anchor.py", file=sys.stderr)
        return 1
    d = load(p)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=140)
    ax = axes[0]
    rows = []
    for k, spec in d["regions"].items():
        st = STYLE[k]
        xs, ys, es, ns = [], [], [], []
        for s in spec["slices"]:
            if not s.get("usable"):
                continue
            if s["n_window"] < MIN_N:
                continue
            f = s["fit"]
            if not np.isfinite(f["rel_sigma"]):
                continue
            # No pT cut: the Z only populates the highest pT slice, so a common
            # pT window would silently drop it. The right panel shows that the
            # residual pT dependence is weak compared with the |eta| trend.
            xs.append(0.5 * (s["abseta"][0] + s["abseta"][1]))
            ys.append(f["rel_sigma"] * 100.0)
            es.append(f["sigma_err"] / f["mu"] * 100.0)
            ns.append(int(s["n_window"]))
            rows.append({"region": k, "abseta_lo": s["abseta"][0],
                         "abseta_hi": s["abseta"][1], "apt_lo": s["apt"][0],
                         "apt_hi": s["apt"][1], "n_window": int(s["n_window"]),
                         "mu": f["mu"], "sigma": f["sigma"],
                         "sigma_err": f["sigma_err"],
                         "rel_sigma_pct": f["rel_sigma"] * 100.0})
        if xs:
            o = np.argsort(xs)
            ax.errorbar(np.array(xs)[o], np.array(ys)[o], yerr=np.array(es)[o],
                        label=st["label"], color=st["color"], marker=st["marker"],
                        ms=6, lw=1.4, capsize=2, alpha=0.9)

    ax.set_xlabel(r"pair $|\eta|$")
    ax.set_ylabel(r"core $\sigma_m/m$  [%]")
    ax.set_title("Dimuon mass resolution vs $|\\eta|$ — real CMS 2012 open data\n"
                 r"(usable slices with $N>2\times10^4$, pair $p_T$ as available per region)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")
    ax.set_xlim(0, 2.5)

    # right panel: pT dependence for J/psi per |eta| bin
    ax2 = axes[1]
    jp = d["regions"]["jpsi"]
    eta_centers = [0.3, 0.9, 1.5, 2.1]
    cmap = plt.get_cmap("viridis")
    for ie, ec in enumerate(eta_centers):
        xs, ys, es = [], [], []
        for s in jp["slices"]:
            if not s.get("usable") or s["n_window"] < MIN_N:
                continue
            lo, hi = s["abseta"]
            if not (lo <= ec <= hi):
                continue
            f = s["fit"]
            xs.append(0.5 * (s["apt"][0] + s["apt"][1]))
            ys.append(f["rel_sigma"] * 100.0)
            es.append(f["sigma_err"] / f["mu"] * 100.0)
        if xs:
            o = np.argsort(xs)
            ax2.errorbar(np.array(xs)[o], np.array(ys)[o], yerr=np.array(es)[o],
                         marker="o", ms=5, lw=1.3, capsize=2,
                         color=cmap(ie / 3.2), label=rf"$|\eta|\approx{ec:.1f}$")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"pair $p_T$  [GeV]")
    ax2.set_ylabel(r"core $\sigma_m/m$  [%]")
    ax2.set_title(r"$J/\psi$: $p_T$ dependence of $\sigma_m/m$ per $|\eta|$ bin")
    ax2.grid(alpha=0.3, which="both")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out = RES / "sigma_rel_vs_eta.png"
    fig.savefig(out)
    print(f"wrote {out}")

    import csv
    csvp = RES / "sigma_rel_slices.csv"
    with csvp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csvp}  ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
