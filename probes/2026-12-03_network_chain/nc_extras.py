# -*- coding: utf-8 -*-
"""Side measurements behind the reasons for the route's own statistic (probe, sandbox; GPU; closed world except X1).

Ziqing 2026-12-03: the route may define its own statistics, "但是要给足理由".  For each choice the design draft
gives a reason, a source, a measured impact and a check; these are the measurements that were still missing.

  X1  How much of a row's error is the model's?  var_m / var_d over the rows, and the rows lost to each threshold.
      (The chain keeps one pair in ten of the pool; the data have 4.8 million pairs.)
  X2  Why a smooth window: the share of a row's response that comes from pairs crossing the window's edges.
      d(row mean) / d(uniform E) through the smooth window (central difference of the statistic), against the same
      with every pair's window weight held fixed -- the second is what automatic differentiation gives for a hard
      window, whose indicator has zero derivative.
  X3  tau = 0.1, 0.25, 0.5 GeV in world M, the statistic redefined on both sides, one training each at the ELL that
      nc_run's world-M stage chose: does the recovered map depend on tau?
  X4  The model's sampling error.  Pseudo-rows from pairs the model does not contain (the other half of the
      extracted pairs), true fields on both sides, no added noise: chi2 with weights 1 / (var_m + var_m2) per degree
      of freedom is 1 when the s^2-moment variance of the model's rows is the right size.
  X5  World M with pseudo-data from those other pairs plus noise of the data's size, weights
      1 / (var_d + var_m + var_m2): is the map still found when the model's sampling error is real, not shared?

Written before the run (2026-12-03; probability):
  X1 (0.6)  the median of var_m / var_d is between 2 and 8.
  X2 (0.6)  summed over the rows, the full response is 0.80 to 0.95 of the fixed-weight one.
  X3 (0.6)  O's correlation with the truth on the fine grid at tau = 0.1 and at tau = 0.5 is within 0.02 of the one
            at tau = 0.25.
  X4 (0.6)  chi2 per degree of freedom between 0.9 and 1.1.
  X5 (0.5)  O's fine-grid correlation is at most 0.05 below X3's at tau = 0.25.
usage: python -B nc_extras.py -> nc_extras.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NC_STAGE", "ka")
import nc_run as R  # noqa: E402

C, T, DEV, NBIN = R.C, R.T, R.DEV, R.NBIN


class SetupTau(R.Setup):
    tau = C.TAU

    def rows(self, fields=None):
        ch = self.ch
        if fields is None:
            m = ch.mass()
        else:
            Ep, Op = fields(ch.eta_p, ch.phi_p)
            En, On = fields(ch.eta_n, ch.phi_n)
            m = ch.mass(Ep.double(), Op.double(), En.double(), On.double())
        return ch.sums(m, self.tau)[1][self.tb]


def pct(a):
    return {"median": float(np.median(a)), "p10": float(np.percentile(a, 10)), "p90": float(np.percentile(a, 90))}


def main():
    t0 = time.time()
    S = SetupTau()
    ch = S.ch
    out = {"label": "probe, sandbox", "n_pairs": ch.n, "n_rows": S.nrow}
    best = float(json.load(open(os.path.join(HERE, "nc_worldm.json"), encoding="utf-8"))["best_ell"])
    out["ell"] = best

    # ---- X1
    d = S.dfold.sum(axis=0)
    s0d_all = d[:, 0]
    ratio = S.var_m / S.var_d
    out["X1"] = {"var_m_over_var_d": pct(ratio), "rows_data_ge_100": int((s0d_all >= 100).sum()), "rows_kept": S.nrow,
                 "share_of_data_pairs_in_kept_rows": float(S.s0d.sum() / s0d_all.sum()),
                 "row_error_inflation_median": float(np.median(np.sqrt(1.0 + ratio)))}
    print("X1  var_m / var_d: median %.2f (10%% %.2f, 90%% %.2f) -> a row's error is %.2f times the data's alone (median) ; rows: %d with 100 data pairs, %d kept (%.1f%% of the data's pairs)"
          % (out["X1"]["var_m_over_var_d"]["median"], out["X1"]["var_m_over_var_d"]["p10"], out["X1"]["var_m_over_var_d"]["p90"],
             out["X1"]["row_error_inflation_median"], out["X1"]["rows_data_ge_100"], S.nrow, 100 * out["X1"]["share_of_data_pairs_in_kept_rows"]), flush=True)

    # ---- X2
    h = 1e-4
    zsum = lambda v: torch.zeros(NBIN, dtype=torch.float64, device=DEV).index_add_(0, ch.bin, v)
    with torch.no_grad():
        up, dn = torch.full_like(ch.rp0_p, h), torch.full_like(ch.rp0_p, -h)
        mp, mm, m0 = ch.mass(up, None, up, None), ch.mass(dn, None, dn, None), ch.mass()
        full = ((ch.sums(mp)[1] - ch.sums(mm)[1]) / (2 * h))[S.tb]
        ws = ch.w * ch.soft(m0)
        s0 = zsum(ws)
        bulk = (zsum(ws * (mp - mm) / (2 * h)) / torch.clamp(s0, min=1e-30))[S.tb]
        s0r = s0[S.tb]
        agg = float((s0r * full).sum() / (s0r * bulk).sum())
        rr = (full / bulk).cpu().numpy()
    out["X2"] = {"full_over_fixed_weight_summed": agg, "per_row": pct(rr), "fixed_weight_response_GeV_per_unit_median": float(np.median(bulk.cpu().numpy()))}
    print("X2  response of a row's mean to a uniform shift: through the smooth window / with the window weights fixed = %.3f summed over rows (per row: median %.3f, 10%% %.3f, 90%% %.3f)"
          % (agg, out["X2"]["per_row"]["median"], out["X2"]["per_row"]["p10"], out["X2"]["per_row"]["p90"]), flush=True)

    # ---- X4 (no training) and the second chain
    ch2 = C.Chain(R.CACHE, pair_stride=2, pair_offset=1)
    with torch.no_grad():
        s0b, mean_b, var_b, w2b = ch2.sums(ch2.mass_truth())
        neff_b = (s0b ** 2 / torch.clamp(w2b, min=1e-300))[S.tb]
        y2 = mean_b[S.tb]
        var2 = var_b[S.tb]
        mt_rows, mt_var = (v[S.tb] for v in ch.sums(ch.mass_truth())[1:3])
        ok2 = neff_b >= 100
        w4 = torch.where(ok2, 1.0 / (mt_var + var2), torch.zeros_like(var2))
        chi4 = float(S.chi2(mt_rows, y2, w4))
        n4 = int(ok2.sum())
        g4 = int(torch.unique(S.grp[ok2]).numel())
    out["X4"] = {"chi2": chi4, "rows": n4, "groups": g4, "chi2_per_dof": chi4 / (n4 - g4)}
    print("X4  independent pairs against the model, true fields on both sides: chi2 %.1f for %d rows in %d groups -> %.3f per degree of freedom" % (chi4, n4, g4, chi4 / (n4 - g4)), flush=True)

    # ---- X3: tau controls in world M
    cmap = ch.cmap.cpu().numpy()
    out["X3"] = {}
    for tau in (0.1, 0.25, 0.5):
        S.tau = tau
        with torch.no_grad():
            var_m = ch.sums(ch.mass(), tau)[2][S.tb].cpu().numpy()
            y_true = ch.sums(ch.mass_truth(), tau)[1][S.tb].cpu().numpy()
        sig = np.sqrt(S.var_d + var_m)
        w = torch.as_tensor(1.0 / (S.var_d + var_m), device=DEV, dtype=torch.float64)
        yA = y_true + np.random.default_rng(20261250).standard_normal(S.nrow) * sig
        tB = torch.as_tensor(y_true + np.random.default_rng(20261251).standard_normal(S.nrow) * sig, device=DEV)
        r = R.train_path(S, yA, w, 11, ells=(best,))[best]
        val = float(S.chi2(r["pred"], tB, w))
        val_true = float(S.chi2(torch.as_tensor(y_true, device=DEV), tB, w))
        c_f, d_f = T.corr(r["O"], cmap)
        out["X3"][str(tau)] = {"train": r["chi2"], "val": val, "val_true_fields": val_true, "corr_fine": c_f, "rms_diff_over_truth": d_f,
                               "corr_binned": T.corr(T.binned_of(r["O"]), T.binned_of(cmap))[0], "E_over_O": R.e_over_o(r["E"], r["O"])}
        print("X3  tau %.2f GeV, ELL %g: train %.1f  held-out %.1f (true fields %.1f) | O against the truth: fine %.3f, 8 x 12 %.4f | rms(E)/rms(O) %.3f   (%.0f s)"
              % (tau, best, r["chi2"], val, val_true, c_f, out["X3"][str(tau)]["corr_binned"], out["X3"][str(tau)]["E_over_O"], time.time() - t0), flush=True)
    S.tau = C.TAU

    # ---- X5: world M with pseudo-data from the other pairs
    with torch.no_grad():
        var_m = ch.sums(ch.mass())[2][S.tb]
    v5 = torch.as_tensor(S.var_d, device=DEV) + var_m + var2
    w5 = torch.where(ok2, 1.0 / v5, torch.zeros_like(v5))
    y5 = (y2 + torch.as_tensor(np.random.default_rng(20261252).standard_normal(S.nrow) * np.sqrt(S.var_d), device=DEV)).cpu().numpy()
    r = R.train_path(S, np.where(ok2.cpu().numpy(), y5, 0.0), w5, 11, ells=(best,))[best]
    c_f, d_f = T.corr(r["O"], cmap)
    out["X5"] = {"train": r["chi2"], "rows": n4, "groups": g4, "corr_fine": c_f, "rms_diff_over_truth": d_f,
                 "corr_binned": T.corr(T.binned_of(r["O"]), T.binned_of(cmap))[0], "E_over_O": R.e_over_o(r["E"], r["O"])}
    print("X5  pseudo-data from other pairs: train chi2 %.1f (rows %d, groups %d) | O against the truth: fine %.3f, 8 x 12 %.4f | rms(E)/rms(O) %.3f   (%.0f s)"
          % (r["chi2"], n4, g4, c_f, out["X5"]["corr_binned"], out["X5"]["E_over_O"], time.time() - t0), flush=True)

    x3 = out["X3"]
    out["tests"] = {"X1": bool(2.0 < out["X1"]["var_m_over_var_d"]["median"] < 8.0), "X2": bool(0.80 < agg < 0.95),
                    "X3": bool(abs(x3["0.1"]["corr_fine"] - x3["0.25"]["corr_fine"]) < 0.02 and abs(x3["0.5"]["corr_fine"] - x3["0.25"]["corr_fine"]) < 0.02),
                    "X4": bool(0.9 < out["X4"]["chi2_per_dof"] < 1.1), "X5": bool(out["X5"]["corr_fine"] > x3["0.25"]["corr_fine"] - 0.05)}
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nc_extras.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
