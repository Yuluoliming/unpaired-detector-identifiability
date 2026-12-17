"""Fisher error sensitivity at an arbitrary expansion point (Round 8 I8).

Combines the Round-6 G2 per-cell error model (bootstrap multiplier and
background-order term) with the shifted expansion point of the FSR fits.
G and J are rebuilt at theta from the per-cell G columns stored in
analytic_jacobian.json, so the result reduces to the G2 numbers at theta0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.selection_recheck import exhaust, sigma_worst  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

AN = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
SENS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_error_sensitivity.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_error_round8.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--theta", required=True, help="a0,b,s_eta,s_phi")
    ap.add_argument("--error-model", choices=["syst", "base"], default="syst",
                    help="syst = G2 rel_eff (bootstrap+bkg); base = measured sigma_err only")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    th = np.array([float(x) for x in args.theta.split(",")], dtype=float)
    assert th.size == 4

    a = json.loads(AN.read_text(encoding="utf-8"))
    sens = json.loads(SENS.read_text(encoding="utf-8"))
    cells = a["cells"]
    G = np.array([[c["G_a0"], c["G_b"], c["G_eta"], c["G_phi"]] for c in cells], float)
    th0 = np.asarray(a["meta"]["theta0"], dtype=float)
    if args.error_model == "syst":
        rel_eff = np.asarray(sens["meta"]["rel_eff"], dtype=float)
    else:
        rel_eff = np.asarray([c["err_meas_pct"] for c in cells], dtype=float) / 100.0
    usable = np.asarray([bool(c["usable"]) for c in cells])
    grid = [[int(c["ieta"]), int(c["ipt"])] for c in cells]
    assert G.shape[0] == rel_eff.size == usable.size

    m0 = float(RESONANCES["jpsi"].mass)
    sd = np.sqrt(np.maximum(G @ (th * th), 1e-30))
    J = m0 * G * th / sd[:, None]
    w = m0 * sd

    def margins(rel):
        A = J[usable] / (rel[usable] * w[usable])[:, None]
        F = A.T @ A
        cov = np.linalg.inv(F)
        return np.sqrt(np.diag(cov)) / np.abs(th) * 100.0, float(np.linalg.cond(F))

    m, cond = margins(rel_eff)
    floor = sigma_worst(J, rel_eff, w, np.where(usable)[0])
    ex = exhaust(J, rel_eff, w, usable, 4, grid)
    base = json.loads(SENS.read_text(encoding="utf-8"))
    out = {
        "meta": {
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_error_round8.py",
            "theta": th.tolist(), "theta0": th0.tolist(),
            "error_model": args.error_model,
            "errors": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_error_sensitivity.json meta.rel_eff "
                       "(bootstrap multiplier and background-order term)" if args.error_model == "syst"
                       else "analytic_jacobian err_meas_pct (measured only)"),
            "J": "per-cell G columns of results/ml/analytic_jacobian.json, "
                 "J = G theta / sqrt(G theta^2)",
            "marginal_definition": "sqrt(diag(inv(F))) / theta * 100",
            "floor_definition": "1/sqrt(lambda_min(F)) over usable cells",
        },
        "marginals_with_syst_pct": m.tolist(),
        "cond_F_with_syst": cond,
        "floor_with_syst": floor,
        "best4_with_syst": ex["best"],
        "best4_over_floor_with_syst": ex["best"] / floor,
        "best4_cells_with_syst": ex["best_cells_grid"],
        "median4_with_syst": ex["median"],
        "median4_over_floor_with_syst": ex["median"] / floor,
        "g2_reference_marginals_pct": base["marginals_with_syst_pct"],
    }
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
