# -*- coding: utf-8 -*-
"""Do the J/psi control bins, by themselves, see a curved background?

The joint fit prefers 12.4 +- 2.1 per cent more background in the J/psi window than the same-sign template times
(k0 + k1 x) fitted on the two control bands gives (experiments/bgscale.py).  That preference comes from the
window's variance rows, which cannot tell more background from a wider or longer-tailed signal.  The control bins
can: if the opposite-sign / same-sign ratio is concave across the range, a straight line through the two bands
underestimates the window.  This script uses the control bins ONLY (no window row, no theta), per cell:

    d_i = fc_i * N_c + (k0 + k1 x_i + k2 x_i^2) * sc_i ,   variance  max(d_i, 1) + rho_c * k(x_i)^2 * sc_i ,
    N_c tied to the layer's N_m by the fit's own tail row, (N_c - N_m0) / (0.2 N_m0),

fitted twice, with k2 fixed at 0 and with k2 free (weights from the linear fit, one reweighting), and compares
the window background B = sum over the window bins of k(x) * sw.  x is the layer's coordinate.  rho_c as fitv2.
Probe, sandbox; data only, no kernel pass.

Written before the run (2026-12-03):
  K0        with k2 fixed at 0 the fitted (k0, k1) agree with kbase2's joint-fit values to within 2 of their
            control-only errors in every cell (the control bins dominate them).
  C1 (0.5)  pooled over the eight cells (inverse-variance), B_quadratic / B_linear is between 1.05 and 1.20.
  C2 (0.5)  k2 is negative in at least six of the eight cells.
  C3 (0.6)  the pooled ratio's error is below 0.04, so the control bins alone can confirm or exclude 1.124.
  C4 (0.5)  the quadratic fit lowers the control bins' chi2 by more than 20 summed over the cells (8 parameters).
usage: python -B ctrl_only.py -> ctrl_only.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-12-03_fit_v2"))
import fitv2 as F  # noqa: E402

KF, RES, MC = F.KF, F.RES, F.MC
J = RES[1]


def fit_cell(rec, dc, rho, N_m0, quad):
    xc, sc, fc = (np.asarray(rec[k], float) for k in ("xc", "sc", "fc"))
    xw, sw = np.asarray(rec["xw"], float), np.asarray(rec["sw"], float)
    cols = [fc, sc, xc * sc] + ([xc * xc * sc] if quad else [])
    A = np.stack(cols, axis=1)
    sig_t = 0.2 * N_m0
    var = np.maximum(dc, 1.0) + rho * sc          # first weights: k = 1
    p = None
    for _ in range(4):
        W = 1.0 / np.sqrt(var)
        Aw = np.vstack([A * W[:, None], np.r_[1.0 / sig_t, np.zeros(A.shape[1] - 1)][None, :]])
        yw = np.r_[dc * W, N_m0 / sig_t]
        p, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
        kv = p[1] + p[2] * xc + (p[3] * xc * xc if quad else 0.0)
        mu = np.clip(fc * p[0] + kv * sc, 0, None)
        var = np.maximum(mu, 1.0) + rho * np.maximum(kv, 0.0) ** 2 * sc
    cov = np.linalg.inv(Aw.T @ Aw)
    r = (dc - (A @ p)) / np.sqrt(var)
    g = np.r_[0.0, sw.sum(), (xw * sw).sum()] if not quad else np.r_[0.0, sw.sum(), (xw * sw).sum(), (xw * xw * sw).sum()]
    B = float(g @ p)
    return {"p": p.tolist(), "err": np.sqrt(np.diag(cov)).tolist(), "chi2": float(r @ r), "n": int(dc.size),
            "B": B, "B_err": float(np.sqrt(g @ cov @ g)), "cov": cov, "g": g}


def main():
    kb = json.load(open(os.path.join(os.path.dirname(HERE), "2026-12-03_fit_v2", "kbase2.json"), encoding="utf-8"))
    x = np.array(kb["par"], float)
    ctx = F.new_context()
    theta, Lr, per = KF.unpack(F.KB.block_par(x, J), J)
    out, num, den, dchi, neg, k0ok = {}, 0.0, 0.0, 0.0, 0, True
    print("cell   k0(joint) k0(ctrl)      k1(joint) k1(ctrl)     k2 +- err   (k2/err)   chi2 lin -> quad  B_lin   B_quad/B_lin +- err   bkg share")
    for k, c in enumerate(KF.CELLS[J]):
        rec = ctx[J]["recs"][k]
        dc = np.asarray(ctx[J]["data"][c]["dc"], float)
        rho, N_m0 = MC.RHO[id(rec)], float(rec["fit"]["N_m"])
        lin, quad = fit_cell(rec, dc, rho, N_m0, False), fit_cell(rec, dc, rho, N_m0, True)
        # error of the ratio: quadratic fit's B error (the linear B is nested and far better determined)
        ratio = quad["B"] / lin["B"]
        rerr = quad["B_err"] / lin["B"]
        N_m, N_c, k0, k1 = per[c]
        k0ok &= abs(lin["p"][1] - k0) < 2 * lin["err"][1] and abs(lin["p"][2] - k1) < 2 * lin["err"][2]
        num += ratio / rerr ** 2
        den += 1 / rerr ** 2
        dchi += lin["chi2"] - quad["chi2"]
        neg += quad["p"][3] < 0
        n_win = float(ctx[J]["data"][c]["n_tot"])
        print("J %2d   %8.4f %8.4f+-%.4f  %8.4f %8.4f+-%.4f  %+8.3f+-%.3f (%+.1f)  %6.1f -> %6.1f   %7.0f  %6.3f +- %.3f   %.3f"
              % (c, k0, lin["p"][1], lin["err"][1], k1, lin["p"][2], lin["err"][2], quad["p"][3], quad["err"][3],
                 quad["p"][3] / quad["err"][3], lin["chi2"], quad["chi2"], lin["B"], ratio, rerr, lin["B"] / n_win), flush=True)
        out[str(c)] = {"joint": {"k0": float(k0), "k1": float(k1), "N_c": float(N_c)},
                       "linear": {kk: vv for kk, vv in lin.items() if kk not in ("cov", "g")},
                       "quadratic": {kk: vv for kk, vv in quad.items() if kk not in ("cov", "g")},
                       "ratio": ratio, "ratio_err": rerr, "rho": rho, "bkg_share_linear": lin["B"] / n_win}
    pooled, perr = num / den, 1 / np.sqrt(den)
    print("pooled B_quad / B_lin = %.3f +- %.3f   (the joint fit's window rows prefer 1.124 +- 0.021)" % (pooled, perr))
    print("chi2 of the control bins, summed: lower by %.1f with 8 more parameters; k2 negative in %d of 8 cells" % (dchi, neg))
    out["pooled_ratio"], out["pooled_err"], out["dchi2_sum"], out["n_k2_negative"] = float(pooled), float(perr), float(dchi), int(neg)
    out["tests"] = {"K0": bool(k0ok), "C1": bool(1.05 <= pooled <= 1.20), "C2": bool(neg >= 6), "C3": bool(perr < 0.04),
                    "C4": bool(dchi > 20)}
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "ctrl_only.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
