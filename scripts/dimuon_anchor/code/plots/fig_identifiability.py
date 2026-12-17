"""Figure for the identifiability boundary: mass width vs per-muon pT error.

Plots the scan from `identifiability_test.py`. The point of the figure is that
the x axis (what the mass peak measures) and the colour axis (what we actually
want) are not the same variable: along a nearly flat mass-width curve the
per-muon pT error changes by a factor of two.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from plots.style import C, apply_style  # noqa: E402

D = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "identifiability_test.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"


def main() -> int:
    apply_style()
    d = json.loads(D.read_text(encoding="utf-8"))
    rows = d["scan"]
    phi = np.array([r["sig_phi_rad"] * 1000 for r in rows])       # mrad
    mass = np.array([r["mass_width_MeV"] for r in rows])
    pt = np.array([r["pt_error_pct"] for r in rows])
    ref = d["R_A"]["mass_width_MeV"]
    best = d["R_B_matched"]

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(phi, mass, "-", lw=1.9, color=C["model"], label="mass core width")
    ax.axhline(ref, ls="--", lw=1.1, color=C["bg"],
               label=f"$R_A$: {ref:.1f} MeV (pT error 1.00%)")
    ax.plot([best["sig_phi_rad"] * 1000], [best["mass_width_MeV"]], "o", ms=8,
            color=C["model_alt"], zorder=5,
            label=f"$R_B$: pT error {best['pt_error_pct']:.2f}%")
    ax.annotate(f"same mass width to {abs(best['mass_rel_diff'])*100:.2f}%\n"
                f"but pT error {d['pt_error_ratio']:.1f}x smaller",
                xy=(best["sig_phi_rad"] * 1000, best["mass_width_MeV"]),
                xytext=(6.0, ref * 1.06), fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=1.0, color=C["bg"]))
    ax.set_xlabel("azimuthal smearing on each muon [mrad]", fontsize=12)
    ax.set_ylabel("dimuon mass core width [MeV]", fontsize=12)
    ax.grid(False)
    ax.legend(fontsize=8.5, loc="upper left", framealpha=0.92)
    ax.text(0.985, 0.03,
            "the mass peak measures this curve, not the pT error",
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, style="italic", color=C["muted"])
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "identifiability_boundary.png", dpi=400, bbox_inches="tight")
    fig.savefig(OUT / "identifiability_boundary.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "identifiability_boundary.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
