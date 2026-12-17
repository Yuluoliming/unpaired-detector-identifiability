# -*- coding: utf-8 -*-
"""Other shapes of a charge-dependent efficiency that the model does not have: what they fake in d and whether the
charge rows' own chi2 sees them.  PROBE, closed world, GPU.  Nothing here is a result.

Label: probe; my check (Fable), no second implementation.  No charge-signed quantity of the data is read: the charge
rows take their values from the chain (pseudo-data), the data give counts and the mean of q^2 only (qc_data.py).

Why.  Ziqing 2026-12-10, item 7: the charge rows go into the main configuration, the alarm is their own chi2 (line: 3
widths above "nothing wrong", detection 90 percent); "建议补测 1-2 种其他效率差形状（台阶/端盖）".  On 2026-12-09 one
shape was run: the efficiency of mu+ times (1 + a x 20 GeV / pT), a = 0.01, 0.0315, 0.07 (qc_run.py world Q3,
qc_run_slope.py).  This script runs the same world with the efficiency of mu+ multiplied by another factor:
    slope    1 + a x 20 GeV / pT(mu+)                                  (the shape of 2026-12-09; here as known answer)
    step     1 + a for pT(mu+) < 40 GeV, 1 above
             reason  a step is what a threshold-like inefficiency of one charge looks like.  40 GeV: the charge ratio
                     data / unweighted full simulation in the endcap differs by 1.8 +- 0.5 percent between the bins
                     35-40 and 40-50 GeV (probes/2026-12-08_charge_asymmetry_counts; generator physics and efficiency
                     are not separated there, so this is a size to try, not a measurement of the efficiency); 40 GeV
                     is also not the class boundary of the rows (30 GeV), where the two classes would see a step best.
             sizes   a = 0.018 (that size) and 0.054 (three times, for the scaling laws)
    endcap   1 + a x 20 GeV / pT(mu+) for |eta(mu+)| >= 1.2 (reconstructed eta), 1 in the barrel
             reason  the same slope confined to the endcap, where the charge ratio moves most; a d that depends on eta
                     is something the field O can represent, so the alarm may be weaker.
             sizes   a = 0.0315 and 0.07 (the two steeper slopes of 2026-12-09, for a direct comparison)
The pT is that of the positive muon after the response at the world's truth, as in qc_block.py.
The driver is qc_run.py, imported unchanged; replaced at run time: its two block classes (subclasses below), its
constant EFF, its output folder, and VW.gn (the solver of sb_solve.py: decision of 2026-12-10, item 11).

Known answer (written before any run)
  KE1  shape "slope", a = 0.0315 reproduces the stored world (slope_0.0315/qc_run_slope.json of 2026-12-09): the
       faked common d, the charge rows' chi2 at the noise-free centre and in the three noisy copies each within 1e-6
       (relative), provided no solve walks the five-failed branch before its last iteration (the new solver then
       follows the old path).
Predictions (written 2026-12-10 before any run; probabilities)
  PE1 (0.6)  step, a = 0.018: the faked common d is between 2e-4 and 8e-4 in absolute value (my estimate from the
             covariance of "pT(mu+) < 40" with q: 4.8e-4).
  PE2 (0.6)  step: between a = 0.018 and 0.054 the faked common d grows by a factor 3 within 10 percent, the charge
             rows' chi2 at the noise-free centre by a factor 9 within 25 percent.
  PE3 (0.5)  step: per unit of faked common d the alarm is weaker than for the slope: chi2 at the centre divided by
             the square of the faked common d is below the slope's 43.7 / (4.392e-4)^2 = 2.27e8.
  PE4 (0.6)  endcap, a = 0.07: the faked d (phi-average of O) of each of the four endcap eta bins is above 3e-4 in
             absolute value and that of each of the four barrel bins is below 2e-4.
  PE5 (0.6)  endcap: per unit of the largest faked d among the eight eta bins the alarm is STRONGER than for the
             slope (rows with mu+ in the endcap and mu- in the barrel move, their mirror rows do not, and a function
             d(eta) cannot give that): chi2 at the centre / (largest faked d)^2 above the slope's value for its own
             largest bin.
  PE6 (0.7)  in every world scale, K and L stay within 0.3 posterior errors of the solve without the charge rows.

usage: QE_SHAPE=step QE_AMP=0.018 python -B qe_run.py   -> <shape>_<amp>/qc_run.json, <shape>_<amp>/qe_run.json
       (NC_SMOKE=1: small pools, one copy, wiring only; QE_CPU=1: on the CPU, for a wiring check while the GPU is busy)
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
QC = os.path.join(PROBES, "2026-12-09_charge_rows_in_the_chain")
SHAPE = os.environ.get("QE_SHAPE", "step")
AMP = float(os.environ.get("QE_AMP", "0.018"))
P_STEP, ETA_ENDCAP = 40.0, 1.2
assert SHAPE in ("slope", "step", "endcap")
OUT = os.path.join(HERE, "%s_%g" % (SHAPE, AMP))
os.makedirs(OUT, exist_ok=True)
sys.argv = [sys.argv[0], "--worlds", "Q3", "--skip-kq3"] + (["--smoke", "--nrep", "1"] if os.environ.get("NC_SMOKE") == "1" else []) + \
    (["--cpu"] if os.environ.get("QE_CPU") == "1" else [])
sys.path.insert(0, QC)
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_solver_bookkeeping"))
import qc_run as Q  # noqa: E402
import sb_solve as SB  # noqa: E402

QB, VW = Q.QB, Q.VW


def factor(amp, pt_pos, abs_eta_pos):
    """The efficiency of the positive muon relative to the model's, per pair."""
    if SHAPE == "slope":
        return 1.0 + amp * 20.0 / pt_pos
    if SHAPE == "step":
        return 1.0 + amp * (pt_pos < P_STEP).to(pt_pos.dtype)
    return 1.0 + amp * (20.0 / pt_pos) * (abs_eta_pos >= ETA_ENDCAP).to(pt_pos.dtype)


class BlockShape(QB.BlockQ):
    """The Z mass rows of the pseudo-data with the fake efficiency (BlockQ.stats with the factor above instead of its own)."""

    def stats(self, x):
        if isinstance(x, str) and x == "truth" and self.eff_amp:
            ch = self.ch
            saved = ch.w
            k = ch.gather(self.truth_x, slice(None)) if self.truth_x is not None else ch.truth(slice(None), with_map=True)
            ptp = ch.gpt_p / (1.0 + torch.where(ch.corr_p, ch.c_p + (1.0 + k[2]) * (ch.r_p - ch.c_p) + k[0] + ch.fo_p * k[1] - k[3] * ch.ipt_p, ch.r_p))
            ch.w = saved * factor(self.eff_amp, ptp, torch.abs(torch.asinh(ch.sh_p)))
            del k, ptp
            try:
                return VW.BlockV.stats(self, x)
            finally:
                ch.w = saved
        return VW.BlockV.stats(self, x)


class ChargeShape(QB.ChargeBlock):
    """The charge rows of the pseudo-data with the fake efficiency (ChargeBlock.terms with the factor above)."""

    def terms(self, vals, sl, hold=False, eff_amp=0.0):
        w, s, chi, clo, q = super().terms(vals, sl, hold=hold, eff_amp=0.0)
        if eff_amp:
            pt, _ = self.muons(vals, sl)
            w = w * factor(eff_amp, pt[0].detach(), torch.abs(torch.asinh(self.ch.sh_p[sl])))
        return w, s, chi, clo, q


def main():
    QB.BlockQ, QB.ChargeBlock = BlockShape, ChargeShape
    Q.EFF, Q.HERE = AMP, OUT
    SB.install_gn(VW)
    Q.main()
    recs, SB.RECORDS[:] = list(SB.RECORDS), []
    R = json.load(open(os.path.join(OUT, "qc_run%s.json" % Q.TAG), encoding="utf-8"))["worlds"]["Q3"]
    a, b = R["without"], R["with"]
    chi_c = float(b["chi2"][2][0])
    chi_r = [float(r["chi2"][2][0]) for r in b["replicas"]]
    mv = (np.array(b["centre"][:24]) - np.array(a["centre"][:24])) / np.array(a["sd_post"][:24])
    ends = [r["end_point"]["full_step_in_posterior_errors"] for r in recs if "end_point" in r]
    early = [k for k, r in enumerate(recs) if any(i["all_five_trials_failed"] for i in r["iterations"][:-1])]
    out = {"label": "probe, closed world; nothing here is a result", "shape": SHAPE, "amplitude": AMP, "p_step_GeV": P_STEP, "eta_endcap": ETA_ENDCAP,
           "charge_rows": R["charge_rows"], "faked_common_d": b["centre"][32], "posterior_error_common_d": b["sd_post"][32],
           "faked_d_per_eta_bin": b["centre"][24:32], "posterior_error_d_per_eta_bin": b["sd_post"][24:32],
           "faked_common_d_without_the_charge_rows": a["centre"][32], "faked_d_per_eta_bin_without_the_charge_rows": a["centre"][24:32],
           "chi2_charge_rows_at_the_centre": chi_c, "chi2_charge_rows_of_the_noisy_copies": chi_r,
           "chi2_mass_rows_at_the_centre_with": b["chi2"][:2], "chi2_mass_rows_at_the_centre_without": a["chi2"][:2],
           "largest_move_of_scale_K_L_in_posterior_errors": float(np.abs(mv).max()),
           "solver": {"solves": len(recs), "solves_with_five_failed_before_the_last_iteration": early,
                      "solves_with_five_failed_in_the_last_iteration": [k for k, r in enumerate(recs) if r["iterations"] and r["iterations"][-1]["all_five_trials_failed"]],
                      "iterations": [r["iterations_done"] for r in recs], "full_step_at_the_end_point_in_posterior_errors": ends,
                      "largest_full_step_at_an_end_point": (max(ends) if ends else None), "solves_above_the_valve": int(sum(v > SB.VALVE for v in ends))}}
    T = out["tests"] = {}
    if SHAPE == "slope" and abs(AMP - 0.0315) < 1e-12 and not Q.SMOKE:
        ref = json.load(open(os.path.join(QC, "slope_0.0315", "qc_run_slope.json"), encoding="utf-8"))
        rel = lambda u, v: abs(u - v) / abs(v)
        d = {"faked_common_d": rel(out["faked_common_d"], ref["faked_common_d"]), "chi2_at_the_centre": rel(chi_c, ref["chi2_charge_rows_at_the_centre"]),
             "chi2_of_the_copies": [rel(u, v) for u, v in zip(chi_r, ref["chi2_charge_rows_of_the_noisy_copies"])]}
        worst = max([d["faked_common_d"], d["chi2_at_the_centre"]] + d["chi2_of_the_copies"])
        T["KE1"] = {"relative_differences": d, "largest": worst, "judged": bool(not early), "pass": (bool(worst < 1e-6) if not early else None)}
    json.dump(out, open(os.path.join(OUT, "qe_run%s.json" % Q.TAG), "w", encoding="utf-8"), indent=1)
    print("%s, a = %g: faked common d %.4e (+- %.2e) ; per eta bin %s ; charge rows chi2 at the centre %.1f, copies %s ; largest move of scale, K, L %.3f"
          % (SHAPE, AMP, out["faked_common_d"], out["posterior_error_common_d"], " ".join("%+.2e" % v for v in out["faked_d_per_eta_bin"]), chi_c,
             " ".join("%.1f" % v for v in chi_r), out["largest_move_of_scale_K_L_in_posterior_errors"]), flush=True)
    print("solver: %d solves, five failed before the last iteration in %s, largest full step at an end point %.4f posterior errors, %d above the valve"
          % (len(recs), early, max(ends) if ends else float("nan"), out["solver"]["solves_above_the_valve"]), flush=True)
    print("tests: " + json.dumps(T), flush=True)


if __name__ == "__main__":
    main()
