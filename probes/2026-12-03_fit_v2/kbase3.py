# -*- coding: utf-8 -*-
"""kbase3: the baseline with the tables expanded at the fitted point (fit version 3).

Label: probe, sandbox; my check (Fable).  Supersedes kbase2.json (Ziqing, 2026-12-03: "先改表重建").

Known answers, written before the run (2026-12-03):
  K0  at theta = theta_ref the model's four numbers per cell are the tables' base numbers exactly (0.0): the shift
      of the argument is wired to both resonances.
  K1  the errors recomputed from the Jacobian at the solution equal the fit's own to 1e-9 relative.
  K2  a refit started at the stored solution moves no theta by more than 2e-3 sigma and chi2 by less than 0.01.
  K3  (checked afterwards, by a kernel pass run AT the new solution) the exact window mean and variance agree with
      this fit's linear model to within 0.3 data errors in every cell.  If not, the expansion point is moved to
      the new solution and the step repeated.
Predictions (probability):
  P1 (0.6)  kappa_g0 moves by between -2.5 and -1.0 kbase2 sigma.
  P2 (0.5)  chi2 differs from kbase2's 567.53 by less than 15.
  P3 (0.6)  the variance row of J/psi cell 3 stays above +3.
  P4 (0.6)  a_g0 and a_g1 each move by less than 0.5 kbase2 sigma.
  P5 (0.5)  no parameter changes tier.
usage: python -B kbase3.py -> kbase3.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv3 as F  # noqa: E402

KF, RES = F.KF, F.RES


def tier(v):
    return "data" if v <= 0.316 else ("prior" if v >= 0.949 else "partial")


def sig_of(J):
    return np.sqrt(np.diag(KF.scaled_cov(J.T @ J)))


def main():
    kb2 = json.load(open(os.path.join(HERE, "kbase2.json"), encoding="utf-8"))
    P = F.PRIOR
    # K0
    k0 = 0.0
    for res in RES:
        base, der, S = KF.model(res)
        fw, mean, var, chg, m = KF.model_moments(F.THETA_REF, res, base, der, S)
        for c in KF.CELLS[res]:
            k0 = max(k0, abs(fw[c] - base[c]["fw"]), abs(mean[c] - base[c]["mean"]), abs(var[c] - base[c]["var"]),
                     abs(chg[c] - base[c]["charge"]))
    o, ctx = F.fit(np.array(kb2["par"], float))
    x, th, sg = o["par"], o["theta"], o["sigma"][:12]
    J = F.jacobian(x, ctx)
    C = KF.scaled_cov(J.T @ J)
    k1 = float(np.max(np.abs(np.sqrt(np.diag(C)) / o["sigma"] - 1.0)))
    o3, _ = F.fit(x)
    k2 = [float(np.max(np.abs(o3["theta"] - th) / sg)), abs(o3["chi2"] - o["chi2"])]
    rho = sg / P
    Ct = C[:12, :12]
    corr = Ct / np.outer(sg, sg)
    off = np.abs(corr - np.eye(12))
    i, j = np.unravel_index(np.argmax(off), off.shape)
    lam, vec = np.linalg.eigh(Ct / np.outer(P, P))
    width = np.sqrt(np.maximum(lam, 0))
    b, n = o["rows"], o["nrow"]
    zrows = sorted(sum([v for k, v in b.items() if k.startswith("Z ") or k == "prior"], []))
    nz = 4 * len(KF.CELLS[RES[0]])
    s_z = sig_of(J[np.ix_(zrows, list(range(12 + nz)))])[:12]
    share_j = 1 - (sg / s_z) ** 2
    roster = [F.NAMES[k] for k in range(12) if share_j[k] > 0.5]
    th2, sg2 = np.array(kb2["theta"]), np.array(kb2["sigma"][:12])
    move = (th - th2) / sg2
    rows = {k: o["r"][b[k]].tolist() for k in ("Z mean", "Z variance", "Z charge", "J mean", "J variance", "J charge")}
    print("K0 %.1e  K1 %.1e  K2 move %.1e sigma dchi2 %.1e" % (k0, k1, k2[0], k2[1]))
    print("chi2 %.4f / %d (kbase2 %.4f)  cycles %d" % (o["chi2"], o["ndf"], kb2["chi2"], o["freeze_cycles"]))
    print("%-9s %13s %11s %6s %-8s %-8s %7s %7s %7s" % ("name", "theta", "sigma", "rho", "tier", "tier2", "move", "s/s2", "shareJ"))
    for k, nm in enumerate(F.NAMES):
        print("%-9s %+13.5e %11.4e %6.3f %-8s %-8s %+7.2f %7.3f %7.3f" % (nm, th[k], sg[k], rho[k], tier(rho[k]),
              kb2["tier"][k], move[k], sg[k] / sg2[k], share_j[k]))
    for k, v in rows.items():
        print("rows %-10s %s   (ss %.1f)" % (k, " ".join("%+.1f" % u for u in v), float(np.dot(v, v))))
    print("blocks " + "  ".join("%s %.1f" % (k, v[0]) for k, v in o["blocks"].items() if v[0] > 3))
    print("largest correlation %s - %s %+.3f; eigen widths %s -> %d fixed by the data; roster %s"
          % (F.NAMES[i], F.NAMES[j], corr[i, j], " ".join("%.3f" % w for w in width), int((width <= 0.316).sum()), roster))
    tests = {"K0": bool(k0 == 0.0), "K1": bool(k1 < 1e-9), "K2": bool(k2[0] < 2e-3 and k2[1] < 0.01),
             "P1": bool(-2.5 <= move[1] <= -1.0), "P2": bool(abs(o["chi2"] - kb2["chi2"]) < 15),
             "P3": bool(rows["J variance"][1] > 3.0), "P4": bool(abs(move[0]) < 0.5 and abs(move[6]) < 0.5),
             "P5": bool([tier(v) for v in rho] == kb2["tier"])}
    print(tests)
    out = {"names": F.NAMES, "label": "probe, sandbox; baseline of the data-stage fit, version 3 (2026-12-03)",
           "theta_ref": F.THETA_REF.tolist(), "chi2": o["chi2"], "nrow": n, "ndf": o["ndf"], "iters": o["iters"],
           "freeze_cycles": o["freeze_cycles"], "blocks": o["blocks"], "rows": rows, "theta": th.tolist(),
           "sigma": o["sigma"].tolist(), "par": x.tolist(), "cov": o["cov"].tolist(), "rho": rho.tolist(),
           "tier": [tier(v) for v in rho], "corr_theta": corr.tolist(),
           "largest_correlation": [F.NAMES[i], F.NAMES[j], float(corr[i, j])],
           "eigen_width_prior_units": width.tolist(), "n_directions_fixed_by_data": int((width <= 0.316).sum()),
           "share_J": share_j.tolist(), "roster": roster, "injection_sizes": np.minimum(3 * sg, 0.5 * P).tolist(),
           "vs_kbase2": {"move_over_sigma2": move.tolist(), "sigma_ratio": (sg / sg2).tolist(), "chi2_2": kb2["chi2"]},
           "known_answers": {"K0": k0, "K1": k1, "K2": k2}, "tests": tests}
    json.dump(out, open(os.path.join(HERE, "kbase3.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
