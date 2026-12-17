# -*- coding: utf-8 -*-
"""Post-hoc sensitivity of step two on data to the J/psi group rows that do not close (probe; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.
POST-HOC: this run was decided AFTER the residuals of the main run were seen (nd_resid.py: the 40 J/psi group rows
whose two muons sit in neighbouring phi bins carry 1,779 of the 1,792 units of chi2 of the J/psi's mean rows, with
opposite signs for the two charge orderings; the 22 rows with both muons in the same phi bin close).  It is not a
replacement of the main reading.  It answers one question: how far do scale, K and L move when those 40 rows are
taken out of the fit (window n = 2, everything else as the main run)?

Written before the run (2026-12-03; probability):
  PS1 (0.6)  the scale moves by less than 1.5 posterior errors (of the main run) in all 8 eta bins.
  PS2 (0.6)  K, averaged over the four bins with |eta| < 1.2, moves by less than 0.01.
  PS3 (0.5)  L moves by less than 2 posterior errors in all 8 bins.
  PS4 (0.8)  the 22 J/psi group rows that stay close: chi2 per row below 2, for the means and for the variances.
Known answer: with no row taken out the run reproduces nd_data_run.json's main run (estimates to 1e-6 of a posterior
error) - checked first.
usage: python -B nd_sens.py -> nd_sens.json
"""
import json
import os
import sys

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ND_STAGE", "none")
import nd_step2 as ND  # noqa: E402

T64 = ND.T64


def main():
    log = lambda s: print(s, flush=True)
    main_run = json.load(open(os.path.join(HERE, "nd_data_run.json"), encoding="utf-8"))["runs"]["n2.0"]
    blocks = [ND.BlockD("Z"), ND.BlockD("J")]
    out = {"label": "probe, sandbox; POST-HOC sensitivity", "runs": {}}
    # ---- known answer: nothing taken out
    data = [blocks[0].data(2), blocks[1].data(2)]
    _, s0 = ND.run(blocks, data, "n2.0 again", log, iters=60)
    e0, sd0 = np.array(main_run["est"]), np.array(main_run["sd"])
    ka = float(np.max(np.abs(np.array(s0["est"]) - e0) / sd0))
    out["known_answer"] = {"largest_difference_in_posterior_errors": ka, "pass": bool(ka < 1e-6)}
    log("known answer: the main run reproduced to %.1e posterior errors -> %s" % (ka, ka < 1e-6))
    # ---- the 40 rows out
    data = [blocks[0].data(2), blocks[1].data(2)]
    dphi = blocks[1].gkey % ND.NP
    keep = (dphi == 0)
    for k in ("w_mu", "w_v"):
        data[1][k] = data[1][k] * T64(keep.astype(float))
    used = int((data[1]["ok"] & keep).sum())
    data[1]["info"] = dict(data[1]["info"], groups_used=used)
    _, s1 = ND.run(blocks, data, "n2.0, J/psi group rows with the muons in the same phi bin only", log, iters=60)
    out["runs"]["same_phi_bin_only"] = s1
    e1 = np.array(s1["est"])
    z = (e1 - e0) / sd0
    inner = [2, 3, 4, 5]
    T = {"PS1": {"scale_moves_in_errors": [float(v) for v in z[0:8]], "hit": bool(np.max(np.abs(z[0:8])) < 1.5)},
         "PS2": {"K_inner_mean_move": float((e1[16:24] - e0[16:24])[inner].mean()), "hit": bool(abs((e1[16:24] - e0[16:24])[inner].mean()) < 0.01)},
         "PS3": {"L_moves_in_errors": [float(v) for v in z[24:32]], "hit": bool(np.max(np.abs(z[24:32])) < 2.0)},
         "PS4": {"chi2_per_row": [s1["chi2"][1][1] / used, s1["chi2"][1][2] / used], "rows": used, "hit": bool(s1["chi2"][1][1] / used < 2.0 and s1["chi2"][1][2] / used < 2.0)}}
    out["tests"] = T
    out["moves"] = {"scale": [float(v) for v in e1[0:8] - e0[0:8]], "K": [float(v) for v in e1[16:24] - e0[16:24]], "L_MeV": [float(1e3 * v) for v in e1[24:32] - e0[24:32]],
                    "K_in_errors": [float(v) for v in z[16:24]]}
    log("moves against the main run: scale [1e-3] %s | K %s | L [MeV] %s" % (" ".join("%+.3f" % (1e3 * v) for v in out["moves"]["scale"]), " ".join("%+.3f" % v for v in out["moves"]["K"]),
                                                                             " ".join("%+.2f" % v for v in out["moves"]["L_MeV"])))
    log("predictions: " + json.dumps(T))
    json.dump(out, open(os.path.join(HERE, "nd_sens.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
