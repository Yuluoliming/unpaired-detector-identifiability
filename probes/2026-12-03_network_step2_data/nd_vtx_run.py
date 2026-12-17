# -*- coding: utf-8 -*-
"""Step two on data again, with the J/psi muons' phi moved to the decay point (probe; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  The project's data treatment is not changed here.

Why.  The J/psi group rows of step two do not close on data (62 mean rows: chi2 1,792 at 2 sigma68).  The cause is a
property of the data, not of the detector response: a third of the J/psi candidates come from b hadrons and decay
millimetres from the beam line, and the stored muon directions are those at the closest approach to the beam line
(../2026-12-03_displaced_charmonium/NOTE.md).  Moving each muon's phi to the decay point removes the mass split
between the two charge orderings (-5.27 -> +0.05 +- 0.08 MeV) with nothing adjustable.  This script puts the moved
data through step two and asks: do the group rows close, and how far do scale, K and L move?

What changes: the J/psi data sums only (nd_data_vtx.py).  The Z's data, the model (prompt J/psi, directions at the
production point), the windows, the background treatment, the priors and the solver are those of nd_step2.py.
Variants and runs:
    same      nothing moved, nothing dropped: n2.0                      known answer KD7
    vtxdrop   phi moved, pairs without a decay point dropped: n2.0 (main variant here), n1.5, n2.5, frozen
    vtx       phi moved where possible, the other pairs kept as stored: n2.0
    drop      nothing moved, pairs without a decay point dropped: n2.0   (the selection alone)
vtxdrop is the main variant because in it every pair is treated alike; in vtx the 12.6% of pairs that cannot be moved
sit almost entirely in one charge ordering.  drop separates what the selection does from what the correction does.
Not redone: the model's weights (fitted to the data's kinematics before any pair was dropped), the prior strengths.

Known answer (written before the run):
  KD7  same at n2.0 reproduces nd_data_run.json's main run: the 40 estimates within 1e-4 of their posterior errors.
Written before the run (2026-12-03; probability):
  PV1 (0.70)  vtxdrop, n2.0: chi2 of the J/psi group mean rows below 200 (main run: 1,792.4 on 62 rows).
  PV2 (0.60)  vtxdrop, n2.0: chi2 of the J/psi group variance rows below 300 (main run: 694.5).
  PV3 (0.60)  vtxdrop minus main, n2.0: L averaged over the eight eta bins moves up (towards zero) by 0.5 to 4 MeV.
  PV4 (0.55)  vtxdrop minus main, n2.0: K averaged over the four bins with |eta| < 1.2 moves down by 0.003 to 0.02.
  PV5 (0.65)  vtxdrop minus main, n2.0: the scale moves by less than 1.5 posterior errors in every eta bin.
  PV6 (0.75)  drop, n2.0: the selection alone does not close the rows: chi2 of the J/psi group mean rows above 1,000.
  PV7 (0.60)  vtx, n2.0: chi2 of the J/psi group mean rows between 100 and 500.
  PV8 (0.60)  vtxdrop, frozen window: chi2 of the J/psi group mean rows below 250 (main run: 1,359.7).
usage: python -B nd_vtx_run.py -> nd_vtx_run.json, nd_vtx_fields.npz
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ND_STAGE", "none")
import nd_step2 as ND  # noqa: E402

NP = ND.NP


def classes(B, x, d):
    """Residuals of the J/psi group rows at the solution, by the signed delta-phi bin of the group."""
    st = B.stats(x)
    n = lambda t: t.cpu().numpy()
    ok = d["ok"]
    with np.errstate(divide="ignore", invalid="ignore"):
        e_mu = np.where(ok, 1.0 / np.sqrt(np.maximum(n(d["w_mu"]), 1e-300)), np.nan)
        e_v = np.where(ok, 1.0 / np.sqrt(np.maximum(n(d["w_v"]), 1e-300)), np.nan)
    dmu, mu_v, y_v = n(d["y_mu"]) - n(st["mu"]), n(st["v"]), n(d["y_v"])
    dph = B.gkey % NP
    out = {}
    for name, sel in (("same_phi_bin", dph == 0), ("mu_minus_one_bin_above", dph == 1), ("mu_minus_one_bin_below", dph == NP - 1), ("other", (dph > 1) & (dph < NP - 1))):
        s = ok & sel
        if not s.any():
            continue
        w = 1.0 / e_mu[s] ** 2
        out[name] = {"rows": int(s.sum()), "signal_pairs": float(d["S0"][s].sum()), "mean_residual_MeV": float(1e3 * np.sum(w * dmu[s]) / w.sum()), "mean_residual_error_MeV": float(1e3 / np.sqrt(w.sum())),
                     "chi2_mean_per_row": float(np.mean((dmu[s] / e_mu[s]) ** 2)), "chi2_variance_per_row": float(np.mean(((y_v[s] - mu_v[s]) / e_v[s]) ** 2)),
                     "variance_data_over_model": float(np.mean(y_v[s] / mu_v[s]))}
    return out


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ref = json.load(open(os.path.join(HERE, "nd_data_run.json"), encoding="utf-8"))["runs"]
    bz = ND.BlockD("Z")
    chain_j = ND.S2.Chain2(ND.NJ.RES["J"]["cache"])
    plan = [("same", "_same", (2,)), ("vtxdrop", "_vtxdrop", (2, 1, 3, 0)), ("vtx", "_vtx", (2,)), ("drop", "_drop", (2,))]
    if ND.SMOKE:                                                           # wiring only: the small pools, two runs, own output files
        plan = [("same", "_same", (2,)), ("vtxdrop", "_vtxdrop", (2, 0))]
    out = {"label": "probe, sandbox; data readings are not results", "runs": {}, "classes": {}}
    fields = {}
    for name, var, wins in plan:
        bj = ND.BlockD("J", chain=chain_j, var=var)
        for wi in wins:
            tag = "%s_%s" % (name, ND.WNAME[wi])
            data = [bz.data(wi), bj.data(wi)]
            x, s = ND.run([bz, bj], data, tag, log, iters=int(os.environ.get("ND_ITERS", "60")), verbose=False)
            s["group_rows_used"] = [d["info"]["groups_used"] for d in data]
            s["phi_rows"] = [bz.nrow, bj.nrow]
            out["runs"][tag] = s
            out["classes"][tag] = classes(bj, x, data[1])
            fields[tag] = x.cpu().numpy()
            c = out["classes"][tag]
            log("%-15s it %2d ; chi2 Z %s | J %s ; J group rows %d ; J classes (rows: residual MeV, chi2/row): %s   (%.0f s)"
                % (tag, s["iterations"], " ".join("%.1f" % v for v in s["chi2"][0]), " ".join("%.1f" % v for v in s["chi2"][1]), s["group_rows_used"][1],
                   " ; ".join("%s %d: %+.3f +- %.3f, %.1f" % (k, v["rows"], v["mean_residual_MeV"], v["mean_residual_error_MeV"], v["chi2_mean_per_row"]) for k, v in c.items()), time.time() - t0))
            json.dump(out, open(os.path.join(HERE, "nd_vtx_run%s.json" % ND.TAG), "w", encoding="utf-8"), indent=1)
        del bj
        torch.cuda.empty_cache()
    np.savez(os.path.join(HERE, "nd_vtx_fields%s.npz" % ND.TAG), **{k.replace(".", "p"): v for k, v in fields.items()})
    # ---- known answer and predictions (not in the smoke: its plan is reduced)
    if not ND.SMOKE:
        R = out["runs"]
        e0, sd0 = np.array(ref["n2.0"]["est"]), np.array(ref["n2.0"]["sd"])
        est = lambda tag: np.array(R[tag]["est"])
        ka = float(np.max(np.abs(est("same_n2.0") - e0) / sd0))
        out["KD7"] = {"largest_difference_in_posterior_errors": ka, "pass": bool(ka < 1e-4)}
        inner = [2, 3, 4, 5]
        mv = est("vtxdrop_n2.0") - e0
        T = {"PV1": {"chi2": R["vtxdrop_n2.0"]["chi2"][1][1], "hit": bool(R["vtxdrop_n2.0"]["chi2"][1][1] < 200.0)},
             "PV2": {"chi2": R["vtxdrop_n2.0"]["chi2"][1][2], "hit": bool(R["vtxdrop_n2.0"]["chi2"][1][2] < 300.0)},
             "PV3": {"L_mean_move_MeV": float(1e3 * mv[24:32].mean()), "hit": bool(0.5 <= 1e3 * mv[24:32].mean() <= 4.0)},
             "PV4": {"K_inner_mean_move": float(mv[16:24][inner].mean()), "hit": bool(-0.02 <= mv[16:24][inner].mean() <= -0.003)},
             "PV5": {"scale_moves_in_errors": [float(v) for v in mv[0:8] / sd0[0:8]], "hit": bool(np.max(np.abs(mv[0:8] / sd0[0:8])) < 1.5)},
             "PV6": {"chi2": R["drop_n2.0"]["chi2"][1][1], "hit": bool(R["drop_n2.0"]["chi2"][1][1] > 1000.0)},
             "PV7": {"chi2": R["vtx_n2.0"]["chi2"][1][1], "hit": bool(100.0 <= R["vtx_n2.0"]["chi2"][1][1] <= 500.0)},
             "PV8": {"chi2": R["vtxdrop_frozen"]["chi2"][1][1], "hit": bool(R["vtxdrop_frozen"]["chi2"][1][1] < 250.0)}}
        out["tests"] = T
        out["moves_vtxdrop_minus_main_n2.0"] = {"scale": [float(v) for v in mv[0:8]], "K": [float(v) for v in mv[16:24]], "L_MeV": [float(1e3 * v) for v in mv[24:32]],
                                                "scale_in_errors": [float(v) for v in mv[0:8] / sd0[0:8]], "K_in_errors": [float(v) for v in mv[16:24] / sd0[16:24]],
                                                "L_in_errors": [float(v) for v in mv[24:32] / sd0[24:32]]}
        log("KD7: same against the main run, largest difference %.1e posterior errors -> %s" % (ka, ka < 1e-4))
        log("moves vtxdrop - main at n2.0: scale [1e-3] %s | K %s | L [MeV] %s" % (" ".join("%+.3f" % (1e3 * v) for v in mv[0:8]), " ".join("%+.4f" % v for v in mv[16:24]), " ".join("%+.2f" % (1e3 * v) for v in mv[24:32])))
        log("predictions: " + json.dumps(T))
    json.dump(out, open(os.path.join(HERE, "nd_vtx_run%s.json" % ND.TAG), "w", encoding="utf-8"), indent=1)
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
