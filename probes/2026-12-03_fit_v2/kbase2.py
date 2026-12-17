# -*- coding: utf-8 -*-
"""kbase2: the baseline of the data-stage fit, version 2; its report and its injection roster.

Label: probe, sandbox; my check (Fable).  Supersedes kbase1.json as the baseline of the twelve numbers (Ziqing,
2026-12-03).  Nothing here may be quoted in the paper until a formal run and a second implementation exist.

Known answers, written before the run (2026-12-03):
  K0  with exactly two freeze cycles: chi2 566.925 to 1e-3 and every theta within 1e-6 sigma of rebuild2.json's
      V8 (the same fit through fitv2).
Changed on 2026-12-03 after the first run: a refit started at the stored solution gave chi2 567.51, not 566.925.
Two cycles are 0.10 sigma short of the fixed point of the freeze-and-fit cycle (measured: moves of 0.38, 0.10,
0.022, 0.0047, 0.0010, 0.0002 sigma; chi2 569.69, 566.92, 567.67, 567.51, 567.54, 567.53, 567.535).  The
baseline is now the fixed point (fitv2.fit's default); K0 is checked with n_freeze = 2 and a new K3 added:
  K3  a refit started at the stored solution moves no theta by more than 2e-3 sigma and chi2 by less than 0.01.
  K1  the errors recomputed here from the Jacobian at the solution equal the fit's own to 1e-9 relative.
  K2  roster arithmetic: with ALL rows the "Z rows + prior" formula's code path returns the joint sigma (0.0).
Predictions (probability):
  P1 (0.7)  a_g0 and a_g1 leave the roster: the share of J/psi in their information is below 0.5.
  P2 (0.8)  kappa_g0 and kappa_g1 stay on it, share above 0.8.
  P3 (0.5)  eps_g0 enters it.
  P4 (0.5)  eight eigen-directions are fixed by the data (seven in kbase1).
  P5 (0.6)  the largest correlation is still c_g1 - s_g1 and above +0.8.
usage: python -B kbase2.py -> kbase2.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv2 as F  # noqa: E402

KF, KB, RES = F.KF, F.KB, F.RES


def tier(v):
    return "data" if v <= 0.316 else ("prior" if v >= 0.949 else "partial")


def sig_of(J):
    return np.sqrt(np.diag(KF.scaled_cov(J.T @ J)))


def main():
    kj = json.load(open(os.path.join(F.JR.FIT, "kjoint.json"), encoding="utf-8"))
    kb1 = json.load(open(os.path.join(F.JR.FIT, "kbase1.json"), encoding="utf-8"))
    v8 = json.load(open(os.path.join(os.path.dirname(HERE), "2026-12-03_rebuild", "rebuild2.json"),
                        encoding="utf-8"))["variants"]["V8"]
    o2, _ = F.fit(np.array(kj["par"], float), n_freeze=2)
    k0 = [abs(o2["chi2"] - v8["chi2"]), float(np.max(np.abs(o2["theta"] - np.array(v8["theta"])) / o2["sigma"][:12]))]
    o, ctx = F.fit(np.array(kj["par"], float))
    o3, _ = F.fit(o["par"])
    k3 = [float(np.max(np.abs(o3["theta"] - o["theta"]) / o["sigma"][:12])), abs(o3["chi2"] - o["chi2"])]
    # ctx keeps the frozen whiteners and pass-two denominators of the baseline fit: it is not touched by o3
    x, th, sg = o["par"], o["theta"], o["sigma"][:12]
    P = F.PRIOR
    J = F.jacobian(x, ctx)
    C = KF.scaled_cov(J.T @ J)
    k1 = float(np.max(np.abs(np.sqrt(np.diag(C)) / o["sigma"] - 1.0)))
    print("K0 chi2 %.6f (V8 %.6f, diff %.1e), max |dtheta| %.1e sigma;  K1 %.1e" % (o["chi2"], v8["chi2"], k0[0], k0[1], k1))
    rho = sg / P
    Ct = C[:12, :12]
    corr = Ct / np.outer(sg, sg)
    off = np.abs(corr - np.eye(12))
    i, j = np.unravel_index(np.argmax(off), off.shape)
    lam, vec = np.linalg.eigh(Ct / np.outer(P, P))
    width = np.sqrt(np.maximum(lam, 0))
    # rows and columns by block
    b, n = o["rows"], o["nrow"]
    zrows = sorted(sum([v for k, v in b.items() if k.startswith("Z ") or k == "prior"], []))
    jrows = sorted(sum([v for k, v in b.items() if k.startswith("J ")], []))
    prows = sorted(b["prior"])
    nz = 4 * len(KF.CELLS[RES[0]])
    zcols = list(range(12)) + list(range(12, 12 + nz))
    jcols = list(range(12)) + list(range(12 + nz, x.size))
    s_all = sig_of(J)[:12]
    k2 = float(np.max(np.abs(s_all / sg - 1.0)))
    s_z = sig_of(J[np.ix_(zrows, zcols)])[:12]
    s_j = sig_of(J[np.ix_(sorted(jrows + prows), jcols)])[:12]
    share_j, share_z = 1 - (sg / s_z) ** 2, 1 - (sg / s_j) ** 2
    roster = [F.NAMES[k] for k in range(12) if share_j[k] > 0.5]
    # data alone: without the twelve prior rows
    keep = [r for r in range(n) if r not in set(prows)]
    s_d = sig_of(J[keep, :])[:12]
    sizes = np.minimum(3 * sg, 0.5 * P)
    th1, sg1 = np.array(kb1["theta"]), np.array(kb1["sigma"][:12])
    print("chi2 %.4f / %d  rows %d  iters %s  freeze cycles %d  K3 move %.1e sigma dchi2 %.1e" % (o["chi2"], o["ndf"], n, o["iters"], o["freeze_cycles"], k3[0], k3[1]))
    print("%-9s %13s %11s %6s %-8s %8s %7s %7s %7s" % ("name", "theta", "sigma", "rho", "tier", "rho_data", "shareJ",
                                                       "shareZ", "move1"))
    for k, nm in enumerate(F.NAMES):
        print("%-9s %+13.5e %11.4e %6.3f %-8s %8.3f %7.3f %7.3f %+7.2f" % (
            nm, th[k], sg[k], rho[k], tier(rho[k]), s_d[k] / P[k], share_j[k], share_z[k], (th[k] - th1[k]) / sg1[k]))
    print("largest correlation %s - %s %+.3f" % (F.NAMES[i], F.NAMES[j], corr[i, j]))
    print("eigen widths (prior units) " + " ".join("%.3f" % w for w in width) + "  -> %d fixed by the data" % int((width <= 0.316).sum()))
    print("roster", roster)
    tests = {"K0": bool(k0[0] < 1e-3 and k0[1] < 1e-6), "K3": bool(k3[0] < 2e-3 and k3[1] < 0.01), "K1": bool(k1 < 1e-9), "K2": bool(k2 < 1e-9),
             "P1": bool(share_j[0] < 0.5 and share_j[6] < 0.5), "P2": bool(share_j[1] > 0.8 and share_j[7] > 0.8),
             "P3": bool(share_j[5] > 0.5), "P4": bool(int((width <= 0.316).sum()) == 8),
             "P5": bool({F.NAMES[i], F.NAMES[j]} == {"c_g1", "s_g1"} and corr[i, j] > 0.8)}
    print(tests)
    out = {"names": F.NAMES, "label": "probe, sandbox; baseline of the data-stage fit, version 2 (2026-12-03)",
           "chi2": o["chi2"], "nrow": n, "ndf": o["ndf"], "iters": o["iters"],
           "blocks": o["blocks"], "theta": th.tolist(), "sigma": o["sigma"].tolist(), "par": x.tolist(),
           "cov": o["cov"].tolist(), "rho": rho.tolist(), "tier": [tier(v) for v in rho],
           "corr_theta": corr.tolist(), "largest_correlation": [F.NAMES[i], F.NAMES[j], float(corr[i, j])],
           "eigen_width_prior_units": width.tolist(), "eigen_vectors": vec.tolist(),
           "n_directions_fixed_by_data": int((width <= 0.316).sum()),
           "sigma_data_alone": s_d.tolist(), "rho_data_alone": (s_d / P).tolist(),
           "sigma_Z_rows_and_prior": s_z.tolist(), "sigma_J_rows_and_prior": s_j.tolist(),
           "share_J": share_j.tolist(), "share_Z": share_z.tolist(), "roster": roster,
           "injection_sizes": sizes.tolist(),
           "vs_kbase1": {"move_over_sigma1": ((th - th1) / sg1).tolist(), "sigma_ratio": (sg / sg1).tolist(),
                         "tier1": kb1["tier"]},
           "freeze_cycles": o["freeze_cycles"], "freeze_moves": o["freeze_moves"], "K3": k3, "tests": tests, "start": "kjoint.json's solution; freeze-and-fit repeated to its fixed point (theta stable to 1e-3 sigma)"}
    json.dump(out, open(os.path.join(HERE, "kbase2.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
