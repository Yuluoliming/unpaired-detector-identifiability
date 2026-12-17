"""Q10: full closure with linear- and cubic-background anchor tables.

The anchor widths are refit with a different background order, the network is
retrained on that anchor table, and the same closure is rerun.  This measures the
propagation of the background choice, not just the anchor-level shift.
"""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"
ARMS = {"linear": ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v32_bglin/hist_validation.json",
        "cubic": ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v32_bgcub/hist_validation.json"}
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/background_order_closure.json"


def compare(base: dict, arm: dict) -> dict:
    flips = []
    max_change = 0.0
    max_cell = None
    for reg in ("jpsi", "psi2s", "ups1s"):
        rb = {(r["ieta"], r["ipt"]): r for r in base["regions"][reg]["rows"]}
        for r in arm["regions"][reg]["rows"]:
            b = rb[(r["ieta"], r["ipt"])]
            if (abs(b["ratio"] - 1) <= 0.1) != (abs(r["ratio"] - 1) <= 0.1):
                flips.append({"region": reg, "ieta": r["ieta"], "ipt": r["ipt"],
                              "base_ratio": b["ratio"], "arm_ratio": r["ratio"]})
            d = abs(r["ratio"] - b["ratio"])
            if d > max_change:
                max_change = d
                max_cell = {"region": reg, "ieta": r["ieta"], "ipt": r["ipt"],
                            "base_ratio": b["ratio"], "arm_ratio": r["ratio"]}
    return {"n_pass": arm["overall_primary"]["n_pass"], "n_bins": arm["overall_primary"]["n_bins"],
            "n_flips_vs_delivered": len(flips), "flips": flips,
            "max_abs_ratio_change": max_change, "max_change_cell": max_cell}


def main() -> int:
    base = json.loads(BASE.read_text())
    rep = {"baseline": {"arm": "v26_meanlim", "n_pass": base["overall_primary"]["n_pass"],
                        "n_bins": base["overall_primary"]["n_bins"]},
           "arms": {}}
    for name, p in ARMS.items():
        rep["arms"][name] = compare(base, json.loads(p.read_text()))
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
