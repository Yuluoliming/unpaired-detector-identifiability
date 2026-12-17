# -*- coding: utf-8 -*-
"""Step two of the network route with the scale's own prior (sp_prior.py): a closed world, then data.

Label: probe; my check (Fable), no second implementation.  Data readings are not results.
The model is the one of probes/2026-12-04_network_step2_direction_term (direction term written in, lever arm fixed,
J/psi data "moved, dropped", model weighted by the pass rate); only the prior of the average of E over phi changes.

Stage closed.  The world of nt_run.stage_closed (kernel + correction layer of kbase2 + the simulated phi map + the
direction term; the fit starts from the bare kernel), rows at the truth, window 2 sigma68.  The same pseudo-data are
fitted with the old and with the wide prior: once without noise, then three replicas with noise of the data's size.
Stage data.  Main model, four windows, two passes each (rows from the kernel's own random part, then at the pass-1
solution), wide prior; before that the 2 sigma68 window once with the old prior (known answer); after that the model
without the direction term in the 2 sigma68 window with the wide prior (the control the interpolation needs).

Known answers (written before the first run, 2026-12-04):
  KC0  closed world without noise, old prior: the 40 estimates equal those stored in nt_closed.json ("W1") to 1e-3
       of their posterior errors.
  KD0  data, 2 sigma68, old prior, two passes: the 40 estimates equal those stored in nt_data.json ("main_n2.0") to
       1e-3 of their posterior errors.
Predictions (2026-12-04, before any run with the wide prior; probability):
  PC1 (0.7) closed world without noise, wide prior: |estimate - truth| of the scale is below 0.10 posterior errors in
            all 8 eta bins (old prior: up to 0.262, at the bins next to the truth's step at |eta| = 1.2).
  PC2 (0.6) the scale's posterior error per bin is 1.03 to 1.30 times the old one.
  PC3 (0.6) L: posterior error per bin 1.00 to 1.15 times the old one, and its estimate minus truth changes by less
            than 0.3 of its error in every bin.
  PC4 (0.7) K changes by less than 0.05 posterior errors in every bin.
  PC5 (0.6) with noise, the rms of the scale's 24 pulls (3 replicas x 8 bins) is 0.6 to 1.4 under the wide prior.
  PC6 (0.6) posterior error / prior: scale below 0.10 in all 8 bins, common scale below 0.04, all 7 differences of
            neighbouring bins below 0.15.
  PD1 (0.6) data, 2 sigma68, wide against the record (old prior): every scale bin moves by less than 0.8 of the
            record's posterior error; the mean of the 8 bins rises by 0.000 to 0.030 x 1e-3.
  PD2 (0.6) the mean of K over the inner four bins moves by less than 0.001; the mean of L over the 8 bins moves by
            less than 0.5 MeV.
  PD3 (0.7) the chi2 of the six row classes together changes by -10 to +1.
  PD4 (0.6) the prior term falls by 15 to 40 (the common level alone cost (0.98 / 0.204)^2 = 23 under the old prior).
usage: SP_STAGE=closed|data python -B sp_run.py     (NC_SMOKE=1: the small pools, wiring only)
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sp_prior as SP  # noqa: E402
import nt_run as R  # noqa: E402

M, FF, ND, S2 = R.M, R.FF, R.ND, R.S2
SMOKE, TAG = M.SMOKE, M.TAG
STAGE = os.environ.get("SP_STAGE", "closed")
ITERS = R.ITERS
SEED = 880451 if SMOKE else 20261851
NT = os.path.join(os.path.dirname(HERE), "2026-12-04_network_step2_direction_term")
E, SD, fmt, k_inner = R.E, R.SD, R.fmt, R.k_inner
INNER = R.INNER


def dump(out, name):
    json.dump(out, open(os.path.join(HERE, "%s%s.json" % (name, TAG)), "w", encoding="utf-8"), indent=1)


def line(tag, s):
    return ("%-22s scale [1e-3] %s | common %.4f +- %.4f | K inner %.4f | L mean %+.2f MeV | prior term %.1f"
            % (tag, fmt(1e3 * E(s)[0:8], "%.3f"), 1e3 * E(s)[40], 1e3 * SD(s)[40], k_inner(s), 1e3 * float(E(s)[24:32].mean()), s["prior_term"]))


# ------------------------------------------------------------------------------------------------ closed world
def stage_closed():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; closed world, the scale's own prior against the old one on the same pseudo-data", "smoke": SMOKE, "seed": SEED, "fits": {}}
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    for ch in (chz, chj):
        ch.point("truth")
    blocks = M.build_blocks(chz, chj)
    xt = S2.truth_vector(chz)
    M.set_model(blocks, M.MAIN, "truth")
    F = out["fits"]

    def fit(tag, data, kind):
        SP.install(kind)
        x, s = ND.run(blocks, data, tag, log, xt, iters=ITERS)
        del x
        torch.cuda.empty_cache()
        log("   " + line(tag, s) + "   (%.0f s)" % (time.time() - t0))
        F[tag] = s
        dump(out, "sp_closed")
        return s

    d0 = R.pseudo(blocks, 2, "line", None)
    so, sw = fit("no noise, old", d0, "old"), fit("no noise, wide", d0, "wide")
    noisy = []
    for k in range(1 if SMOKE else 3):
        d = R.pseudo(blocks, 2, "line", SEED + k)
        noisy.append((fit("seed %d, old" % (SEED + k), d, "old"), fit("seed %d, wide" % (SEED + k), d, "wide")))
        del d
    T = out["tests"] = {}
    if not SMOKE:
        ref = json.load(open(os.path.join(NT, "nt_closed.json"), encoding="utf-8"))["worlds"]["W1"]
        kc0 = float(np.max(np.abs(E(so)[:40] - E(ref)) / SD(ref)))
        T["KC0"] = {"largest_difference_in_posterior_errors": kc0, "pass": bool(kc0 < 1e-3)}
    tr = np.array(so["truth"])
    bo, bw = (E(so) - tr) / SD(so), (E(sw) - tr) / SD(sw)
    T["PC1"] = {"scale_minus_truth_in_errors_old": [float(v) for v in bo[0:8]], "wide": [float(v) for v in bw[0:8]],
                "common_scale_minus_truth_1e-3": {"old": float(1e3 * (E(so) - tr)[40]), "wide": float(1e3 * (E(sw) - tr)[40])},
                "hit": bool(np.max(np.abs(bw[0:8])) < 0.10)}
    r = SD(sw)[0:8] / SD(so)[0:8]
    T["PC2"] = {"posterior_error_ratio_wide_over_old": [float(v) for v in r], "hit": bool(r.min() >= 1.03 and r.max() <= 1.30)}
    rl = SD(sw)[24:32] / SD(so)[24:32]
    dl = ((E(sw) - E(so)) / SD(so))[24:32]
    T["PC3"] = {"L_error_ratio": [float(v) for v in rl], "L_move_in_errors": [float(v) for v in dl],
                "L_minus_truth_MeV_old": [float(1e3 * v) for v in (E(so) - tr)[24:32]], "L_minus_truth_MeV_wide": [float(1e3 * v) for v in (E(sw) - tr)[24:32]],
                "hit": bool(rl.min() >= 1.00 and rl.max() <= 1.15 and np.max(np.abs(dl)) < 0.3)}
    dk = ((E(sw) - E(so)) / SD(so))[16:24]
    T["PC4"] = {"K_move_in_errors": [float(v) for v in dk], "hit": bool(np.max(np.abs(dk)) < 0.05)}
    rms = lambda j, a, b: float(np.sqrt(np.mean(np.square([v for pair in noisy for v in pair[j]["pull"][a:b]]))))
    out["pull_rms"] = {name: {"old": rms(0, a, b), "wide": rms(1, a, b)} for name, a, b in (("scale", 0, 8), ("K", 16, 24), ("L", 24, 32), ("common scale", 40, 41), ("scale differences", 41, 48))}
    T["PC5"] = {"pull_rms_scale": out["pull_rms"]["scale"], "hit": bool(0.6 <= out["pull_rms"]["scale"]["wide"] <= 1.4)}
    rho = np.array(sw["rho"])
    T["PC6"] = {"scale": [float(v) for v in rho[0:8]], "common_scale": float(rho[40]), "differences": [float(v) for v in rho[41:48]],
                "old": {"scale": so["rho"][0:8], "common_scale": so["rho"][40], "differences": so["rho"][41:48]},
                "hit": bool(rho[0:8].max() < 0.10 and rho[40] < 0.04 and rho[41:48].max() < 0.15)}
    out["corr_scale_L"] = {"old": so["corr_scale_L"], "wide": sw["corr_scale_L"]}
    for n, b in (("old ", bo), ("wide", bw)):
        log("no noise, %s: scale minus truth [errors] %s | common %+.3f | differences %s" % (n, fmt(b[0:8], "%+.3f"), b[40], fmt(b[41:48], "%+.2f")))
    log("posterior error wide / old: scale %s | L %s" % (fmt(r, "%.3f"), fmt(rl, "%.3f")))
    log("pull rms (3 replicas): " + json.dumps(out["pull_rms"]))
    log("tests: " + json.dumps(T))
    out["wall_s"] = time.time() - t0
    dump(out, "sp_closed")


# ------------------------------------------------------------------------------------------------ data
def stage_data():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; step two on data with the scale's own prior; data readings are not results", "smoke": SMOKE, "runs": {}}
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    chains = (chz, chj)
    Rn, fields = out["runs"], {}

    def solve(tag, wi):
        blocks = M.build_blocks(chz, chj)
        data = [B.data(wi) for B in blocks]
        x, s = ND.run(blocks, data, tag, log, iters=ITERS)
        s["J"] = FF.reading(blocks[1], x, data[1])
        log("   " + line(tag, s) + "   (%.0f s)" % (time.time() - t0))
        log("   %s: %s" % (tag, R.short(s["J"])))
        del blocks, data
        torch.cuda.empty_cache()
        return x, s

    def two_passes(name, wi, kind, mode=M.MAIN):
        SP.install(kind)
        for ch in chains:
            ch.mode = mode
            ch.set_split(True)
            ch.point(None)
        if mode == "off":
            x, s = solve(name, wi)
        else:
            xa, sa = solve(name + " pass 1", wi)
            moved = [ch.point(xa) for ch in chains]
            del xa
            x, s = solve(name, wi)
            again = [int((ch.rows(x) != ch.bin).sum()) for ch in chains]
            s["pass_1"] = {"est": sa["est"], "chi2": sa["chi2"], "pairs_whose_row_changed_before_pass_2": moved, "pairs_whose_row_would_change_again": again,
                           "largest_move_in_posterior_errors": float(np.max(np.abs(E(s) - E(sa)) / SD(s)))}
        Rn[name], fields[name] = s, x.cpu().numpy()
        del x
        torch.cuda.empty_cache()
        dump(out, "sp_data")

    two_passes("old_n2.0", 2, "old")
    for wi in ((2, 0) if SMOKE else (2, 1, 3, 0)):
        two_passes("wide_%s" % ND.WNAME[wi], wi, "wide")
    two_passes("wide_off_n2.0", 2, "wide", mode="off")
    np.savez(os.path.join(HERE, "sp_fields%s.npz" % TAG), **{k.replace(".", "p"): v for k, v in fields.items()})
    if not SMOKE:
        rec = json.load(open(os.path.join(NT, "nt_data.json"), encoding="utf-8"))["runs"]
        T = out["tests"] = {}
        ro, o, w = rec["main_n2.0"], Rn["old_n2.0"], Rn["wide_n2.0"]
        kd0 = float(np.max(np.abs(E(o)[:40] - E(ro)) / SD(ro)))
        T["KD0"] = {"largest_difference_in_posterior_errors": kd0, "pass": bool(kd0 < 1e-3)}
        mv = ((E(w)[:40] - E(ro)) / SD(ro))
        dm = float(1e3 * (E(w)[0:8].mean() - E(ro)[0:8].mean()))
        T["PD1"] = {"scale_move_in_the_records_errors": [float(v) for v in mv[0:8]], "rise_of_the_mean_of_8_bins_1e-3": dm,
                    "hit": bool(np.max(np.abs(mv[0:8])) < 0.8 and 0.0 <= dm <= 0.030)}
        dk, dl = k_inner(w) - k_inner(ro), float(1e3 * (E(w)[24:32].mean() - E(ro)[24:32].mean()))
        T["PD2"] = {"K_inner_move": dk, "L_mean_move_MeV": dl, "K_move_in_errors": [float(v) for v in mv[16:24]], "L_move_in_errors": [float(v) for v in mv[24:32]],
                    "hit": bool(abs(dk) < 0.001 and abs(dl) < 0.5)}
        tot = lambda s: float(sum(sum(p) for p in s["chi2"]))
        T["PD3"] = {"chi2_six_classes_record": tot(ro), "wide": tot(w), "change": tot(w) - tot(ro), "hit": bool(-10.0 <= tot(w) - tot(ro) <= 1.0)}
        dp = ro["prior_term"] - w["prior_term"]
        T["PD4"] = {"prior_term_record": ro["prior_term"], "wide": w["prior_term"], "fall": dp, "hit": bool(15.0 <= dp <= 40.0)}
        out["moves_against_the_record_by_window"] = {
            wn: {"scale_in_errors": [float(v) for v in ((E(Rn["wide_" + wn])[:40] - E(rec["main_" + wn])) / SD(rec["main_" + wn]))[0:8]],
                 "K": [float(v) for v in (E(Rn["wide_" + wn])[:40] - E(rec["main_" + wn]))[16:24]],
                 "L_MeV": [float(1e3 * v) for v in (E(Rn["wide_" + wn])[:40] - E(rec["main_" + wn]))[24:32]],
                 "chi2_change": tot(Rn["wide_" + wn]) - tot(rec["main_" + wn])} for wn in ND.WNAME}
        log("tests: " + json.dumps(T))
    out["wall_s"] = time.time() - t0
    dump(out, "sp_data")
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    {"closed": stage_closed, "data": stage_data}[STAGE]()
