"""Scaling of the response information with the number of anchor cells."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

import matplotlib.pyplot as plt  # noqa: E402
from plots.style import C, apply_style  # noqa: E402

D = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "anchor_scaling.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "paper"


def main() -> int:
    apply_style()
    d = json.loads(D.read_text(encoding="utf-8"))
    curve = {int(k): v for k, v in d["curve"].items()}
    m = np.array(sorted(curve))
    best = np.array([curve[int(k)]["sigma_best"] for k in m])
    med = np.array([curve[int(k)]["sigma_median"] for k in m])
    worst = np.array([curve[int(k)]["sigma_worst"] for k in m])
    floor = d["all_cells"]["sigma_weakest"]

    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.fill_between(m, best, worst, color=C["model"], alpha=0.15,
                    label="range over random subsets")
    ax.plot(m, med, "o-", color=C["model"], ms=5, lw=1.4, label="median subset")
    ax.plot(m, best, "--", color=C["model_alt"], lw=1.1, label="best subset")
    ax.axhline(floor, color="k", ls=":", lw=1.2,
               label=f"floor set by the anchor precision ({floor:.2e})")
    ax.set_yscale("log")
    ax.set_xlabel("number of anchor cells used")
    ax.set_ylabel(r"$1/\sqrt{\lambda_{\min}}$  (1$\sigma$ on the weakest direction)")
    ax.set_xticks(m[::2])
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.95)
    ax.set_ylim(1.1e-4, 4.0)
    ax.set_title("Where the anchor cells are matters more than how many",
                 fontsize=9)

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"anchor_scaling.{ext}", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / "anchor_scaling.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
