# -*- coding: utf-8 -*-
"""Does the pass weight of the J/psi model move the model's mass through the radiated photon?  PROBE, CPU only.

Why.  Section 12 of the NOTE: the pass weight of the J/psi model (probability that both muons have a global track,
a map of (D, 1/pT+, 1/pT-, eta+, eta-) measured on data in the peak core) raises the J/psi template's peak by
0.46e-4 and, through the fields, the Upsilon's delta by 0.36e-4.  The weight is evaluated at the GENERATED
kinematics after radiation.  A pair that radiated lies off the J/psi mass shell; the map was trained on a shell
only +-2 % thick, so its value off the shell is an extrapolation.  If the weight is correlated with the radiated
energy, it moves the mean of the generated mass inside any window, and with it the scale that the J/psi rows ask
for.  That part would not be a property of the detector but of where the map is evaluated.

What is computed (pooled over all pairs of the J/psi model pool; weights of the chain before the pass weight):
  inside a window of the bare-kernel mass (kernel alone, no fields), |m_bare - 3.0969| < W, W = 0.066 and 0.150 GeV:
     mean of m_bare with and without the pass weight                  -> the weight's total effect on the window mean
     mean of m_gen (generated mass, after radiation) with and without -> the part that comes through the radiation
     mean of m_bare - m_gen with and without                          -> the part that comes through the response
  the same with the map evaluated ON the mass shell: both generated pT multiplied by 3.0969 / m_gen (angles kept)
  the same by the sign of D.
This is a pooled diagnostic; the rows of the solve are per group, in windows of 2 sigma68, with side bands removed.

Known answer (written before the run)
  KT0  the mean of the pass weight over the pairs with |m_bare - 3.0969| < 0.060 reproduces
       `probes/2026-12-03_decay_point_selection/ds_apply.json: model.eps.mean_eps` to 1e-5 (the network runs on the
       CPU here and ran on the GPU there).
  KT1  with the weight set to a constant, every "effect" is zero to 1e-12 GeV.
Predictions (written 2026-12-09 before the run; probabilities)
  PT1 (0.6) the part through the radiation is below 0.03 MeV in absolute value (W = 0.066).
  PT2 (0.6) the total effect of the weight on the pooled window mean is between +0.05 and +0.25 MeV (W = 0.066).
  PT3 (0.7) evaluating the map on the mass shell changes the total effect by less than 0.03 MeV.

usage: CUDA_VISIBLE_DEVICES=-1 python -B gt_pass_fsr_check.py   -> gt_pass_fsr_check.json
"""
import json
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
DS = os.path.join(PROBES, "2026-12-03_decay_point_selection")
sys.path.insert(0, DS)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=-1: the GPU belongs to the queue"
torch.set_num_threads(4)
import ds_pass as P  # noqa: E402
from dc_common import mass  # noqa: E402

CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/j_chain.npz"
M0, M_MU = 3.0969, 0.1056583745
wrap = lambda a: (a + math.pi) % (2.0 * math.pi) - math.pi


def main():
    z = np.load(CACHE)
    g = lambda k: np.asarray(z[k], dtype=np.float64)
    w0 = g("w")
    ptp, ptn, ep, en, pgp, pgn = g("gpt_p"), g("gpt_n"), g("eg_p"), g("eg_n"), g("pg_p"), g("pg_n")
    D = wrap(pgn - pgp)
    m_gen = mass(ptp, ep, pgp, ptn, en, pgn)
    p1, p2 = ptp / (1.0 + g("r_p")), ptn / (1.0 + g("r_n"))
    chp, chn, shp, shn = np.cosh(g("er_p")), np.cosh(g("er_n")), np.sinh(g("er_p")), np.sinh(g("er_n"))
    mm = M_MU * M_MU
    e1, e2 = np.sqrt(p1 * p1 * chp ** 2 + mm), np.sqrt(p2 * p2 * chn ** 2 + mm)
    m_bare = np.sqrt(np.clip(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (g("cdphi") + shp * shn)), 0.0, None))
    net, sc = P.load_net(os.path.join(DS, "ds_pass_net.pt"))
    eps = P.predict(net, P.features(D, ptp, ptn, ep, en, sc))
    f = M0 / m_gen
    eps_on = P.predict(net, P.features(D, ptp * f, ptn * f, ep, en, sc))
    out = {"label": "probe, CPU; pooled diagnostic of the J/psi model pool; not a result", "pairs": int(w0.size),
           "share_of_weight_more_than_3_MeV_below_the_pole": float((w0 * (m_gen < M0 - 0.003)).sum() / w0.sum())}
    core = np.abs(m_bare - M0) < 0.060
    ref = json.load(open(os.path.join(DS, "ds_apply.json"), encoding="utf-8"))["model"]["eps"]["mean_eps"]
    got = float((w0 * core * eps).sum() / (w0 * core).sum())
    T = out["tests"] = {"KT0": {"mean_eps_core": got, "recorded": ref, "difference": got - ref, "pass": bool(abs(got - ref) < 1e-5)}}

    def effects(wgt, sel):
        a, b = w0 * sel, w0 * sel * wgt
        mean = lambda v, ww: float((ww * v).sum() / ww.sum())
        return {"total_MeV": 1e3 * (mean(m_bare, b) - mean(m_bare, a)), "through_radiation_MeV": 1e3 * (mean(m_gen, b) - mean(m_gen, a)),
                "through_response_MeV": 1e3 * (mean(m_bare - m_gen, b) - mean(m_bare - m_gen, a)),
                "mean_m_gen_minus_pole_MeV": [1e3 * (mean(m_gen, a) - M0), 1e3 * (mean(m_gen, b) - M0)],
                "mean_weight": float(b.sum() / a.sum())}

    const = effects(np.full(w0.size, 0.7), np.abs(m_bare - M0) < 0.066)
    T["KT1"] = {"largest_GeV": 1e-3 * max(abs(const[k]) for k in ("total_MeV", "through_radiation_MeV", "through_response_MeV")),
                "pass": bool(max(abs(const[k]) for k in ("total_MeV", "through_radiation_MeV", "through_response_MeV")) < 1e-9)}
    R = out["windows"] = {}
    for W in (0.066, 0.150):
        win = np.abs(m_bare - M0) < W
        R["%.3f" % W] = {"generated_kinematics": {"all": effects(eps, win), "D>0": effects(eps, win & (D > 0)), "D<0": effects(eps, win & (D < 0))},
                         "on_the_mass_shell": {"all": effects(eps_on, win), "D>0": effects(eps_on, win & (D > 0)), "D<0": effects(eps_on, win & (D < 0))}}
    # how the weight varies with the radiated energy, at fixed sign of D: slope of ln(eps) against ln(m_gen / M0), pairs within 0.066
    win = np.abs(m_bare - M0) < 0.066
    S = out["slope_of_ln_weight_against_ln_generated_mass"] = {}
    for name, e in (("generated_kinematics", eps), ("on_the_mass_shell", eps_on)):
        for lab, sel in (("D>0", win & (D > 0)), ("D<0", win & (D < 0))):
            x, y, ww = np.log(m_gen[sel] / M0), np.log(np.clip(e[sel], 1e-6, None)), w0[sel]
            xm, ym = (ww * x).sum() / ww.sum(), (ww * y).sum() / ww.sum()
            S[name + " " + lab] = float((ww * (x - xm) * (y - ym)).sum() / (ww * (x - xm) ** 2).sum())
    a = R["0.066"]["generated_kinematics"]["all"]
    b = R["0.066"]["on_the_mass_shell"]["all"]
    T["PT1"] = {"through_radiation_MeV": a["through_radiation_MeV"], "hit": bool(abs(a["through_radiation_MeV"]) < 0.03)}
    T["PT2"] = {"total_MeV": a["total_MeV"], "in_1e-4": a["total_MeV"] / (1e3 * M0) * 1e4, "hit": bool(0.05 <= a["total_MeV"] <= 0.25)}
    T["PT3"] = {"total_on_shell_MeV": b["total_MeV"], "change_MeV": b["total_MeV"] - a["total_MeV"], "hit": bool(abs(b["total_MeV"] - a["total_MeV"]) < 0.03)}
    json.dump(out, open(os.path.join(HERE, "gt_pass_fsr_check.json"), "w", encoding="utf-8"), indent=1)
    for W, B in R.items():
        for name, C in B.items():
            for lab, e in C.items():
                print("W %s  %-22s %-4s total %+8.4f MeV = radiation %+8.4f + response %+8.4f ; <m_gen> - pole %+.3f -> %+.3f MeV ; mean weight %.4f"
                      % (W, name, lab, e["total_MeV"], e["through_radiation_MeV"], e["through_response_MeV"], e["mean_m_gen_minus_pole_MeV"][0],
                         e["mean_m_gen_minus_pole_MeV"][1], e["mean_weight"]))
    print("slopes d ln(weight) / d ln(m_gen):", json.dumps(S))
    print("tests: " + json.dumps(T))


if __name__ == "__main__":
    main()
