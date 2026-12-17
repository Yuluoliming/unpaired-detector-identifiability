"""Q9: pass count versus injected event-level common pT-scale variance.

Reads the closure directories written by validate_hist.py --common-rho and
summarises the primary pass count.  rho is the variance of the multiplicative
pT scale, so sqrt(rho) is the fractional amplitude.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = [("0", "v26_common_zero"), ("4.1e-5", "v26_common_4p1em5"),
        ("4.1e-3", "v26_common_4p1em3")]
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json"


def main() -> int:
    rows = []
    for rho, name in RUNS:
        p = ROOT / f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{name}/hist_validation.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        per = {}
        for reg in ("jpsi", "psi2s", "ups1s"):
            b = d["regions"][reg]
            per[reg] = {"n_bins": b["n_bins"], "n_pass": b["n_pass"],
                        "median_ratio": b["median_ratio"]}
        rows.append({"rho": float(rho), "amplitude_pct": 100 * float(np.sqrt(float(rho))),
                     "n_pass": d["overall_primary"]["n_pass"],
                     "n_bins": d["overall_primary"]["n_bins"], "regions": per})
    rep = {"definition": "event-level multiplicative pT scale applied to both muons; "
                         "rho = variance, sqrt(rho) = fractional amplitude",
           "runs": rows,
           "note": "the injection is applied to the simulated response only; the truth "
                   "is rebuilt from observed pairs, so this is a response-side common "
                   "mode, not a measurement of the data's common mode"}
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
