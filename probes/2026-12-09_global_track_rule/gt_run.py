# -*- coding: utf-8 -*-
"""Step two of the field configuration with the Z data under the rule "both muons have a global track" (probe; GPU).

Label: probe; my check (Fable), no second implementation.  Data readings are not results.
Ziqing 2026-12-09: "改，模型乘通过率".  The model, the prior and the J/psi are those of probes/2026-12-04_scale_prior
(direction term written in, lever arm fixed, the scale's own prior, J/psi data "moved, dropped" with its pass map).
What changes, for the Z only:
    data       nd_data_Z_glob.npz (gt_data_z.py): opposite-sign and same-sign pairs with both muons kept by the rule.
    model      every pair times gt_common.pair_pass at its generated pT and eta (gt_pass.py: per-muon table from the
               full simulation; the two muons independent; in the simulation that product reproduces the kept share
               within 0.0034 per cell and sign of the opening angle).
    same-sign factor of the group rows   1.75 instead of 1.5.
               reason   the rule removes 35% of the same-sign pairs and less of the opposite-sign background, so the
                        factor that turns same-sign pairs into background grows.
               source   the fitted factor per cell over 60-120 GeV, same estimator before and after (zw_refit.json,
                        variants A and G): 1.59 1.71 1.65 1.56 1.64 -> 1.87 1.91 1.93 1.78 2.03, ratio 1.17 (mean of
                        five cells); 1.5 x 1.17 = 1.75.  With |dxy| < 0.05 cm as well: ratio 1.19, factor 1.78.
               effect   measured here: the runs "kss1.5" and "kss2.0".
Runs (two passes each: rows from the kernel's own random part, then at the pass-1 solution; 2 sigma68 unless named):
    record      Z data and model as on 2026-12-04, factor 1.5                         -> known answer KG2
    main_<w>    the rule, pass weight, factor 1.75; windows n2.0 (the one to read), n1.5, n2.5, frozen
    noweight    the rule on the data, no pass weight on the model                     -> effect of the weight
    kss1.5, kss2.0   the rule, pass weight, other factors                             -> effect of the factor
    dxy         data nd_data_Z_globdxy.npz (|dxy| < 0.05 cm too), factor 1.78         -> effect of the kernel's other cut

Known answer (written before the run, 2026-12-09):
  KG2  run "record": the 48 estimates equal those stored in sp_data.json ("wide_n2.0") within 1e-3 of their
       posterior errors (GPU sums are reproducible to about 1e-13 only).
Predictions (2026-12-09, before any run under the rule; probability).  "Record" = sp_data.json, wide_n2.0 / wide_frozen.
  PG1 (0.6) main_n2.0: every scale bin moves by less than 1.5 of the record's posterior errors; the mean of the eight
            bins moves by -0.08 to +0.02 (in 1e-3).
  PG2 (0.6) main_n2.0: the mean of K over the inner four bins moves by less than 0.003; the mean of L over the eight
            bins by less than 1.0 MeV.
  PG3 (0.6) main_frozen: the chi2 of the Z group-variance rows falls by at least 30 from the record's 425.1.
  PG4 (0.6) main_n2.0: chi2 per row of the Z phi rows between 0.86 and 0.90 (record 3567.9 / 4054 = 0.880).
  PG5 (0.7) noweight against main_n2.0: all 40 readings (scale, d-differences, K, L, 8 each, and the 8 of O) within
            0.2 posterior errors.
  PG6 (0.6) kss1.5 and kss2.0 against main_n2.0: K within 1.0 posterior error in every bin, the scale within 0.3.
  PG7 (0.6) dxy against main_n2.0: all 40 readings within 0.3 posterior errors.
  PG8 (0.5) main_n2.0: the chi2 of the J/psi group-variance rows changes by less than 5 from the record's 100.3.
Added 2026-12-09 after the first smoke (the GPU was held by another program; see NOTE.md):
  GT_RUNS     comma-separated run names, in the order to run them (default: all, in the order above); results are
              added to gt_run.json and gt_fields.npz if these exist, so the runs can be spread over several calls.
  GT_THREADS  number of CPU threads for torch (CUDA_VISIBLE_DEVICES= runs the whole solve on the CPU).
  KG2s (written before it was looked at)  smoke pools, run "record": the 48 estimates equal those of
              sp_data_smoke.json ("wide_n2.0", GPU, 2026-12-04) within 1e-3 of their posterior errors.
usage: python -B gt_run.py     (NC_SMOKE=1: the small pools, wiring only)  -> gt_run.json, gt_fields.npz
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
SPD = os.path.join(PROBES, "2026-12-04_scale_prior")
sys.path.insert(0, HERE)
sys.path.insert(0, SPD)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_network_step2_direction_term"))
import sp_prior as SP  # noqa: E402
import nt_run as R  # noqa: E402
import gt_common as G  # noqa: E402

M, FF, ND = R.M, R.FF, R.ND
DA = FF.DA
T64, SMOKE, TAG = M.T64, M.SMOKE, M.TAG
ITERS = R.ITERS
E, SD, fmt, k_inner = R.E, R.SD, R.fmt, R.k_inner
KSS_RULE, KSS_DXY = 1.75, 1.78
PLAN = {"record": (2, "", None, False), "main_n2.0": (2, "_glob", KSS_RULE, True), "main_n1.5": (1, "_glob", KSS_RULE, True), "main_n2.5": (3, "_glob", KSS_RULE, True),
        "main_frozen": (0, "_glob", KSS_RULE, True), "noweight": (2, "_glob", KSS_RULE, False), "kss1.5": (2, "_glob", 1.5, True), "kss2.0": (2, "_glob", 2.0, True),
        "dxy": (2, "_globdxy", KSS_DXY, True)}                 # name: (window index, Z data variant, same-sign factor, pass weight)
RUNS = [r for r in os.environ.get("GT_RUNS", "record,main_n2.0" if SMOKE else ",".join(PLAN)).split(",") if r]
if os.environ.get("GT_THREADS"):
    torch.set_num_threads(int(os.environ["GT_THREADS"]))


def line(tag, s):
    return ("%-12s scale [1e-3] %s | common %.4f +- %.4f | K inner %.4f | L mean %+.2f MeV | prior %.1f | chi2 Z %s (%d + %d rows) J %s (%d + %d)"
            % (tag, fmt(1e3 * E(s)[0:8], "%.3f"), 1e3 * E(s)[40], 1e3 * SD(s)[40], k_inner(s), 1e3 * float(E(s)[24:32].mean()), s["prior_term"],
               fmt(s["chi2"][0], "%.1f"), s["rows"][0][0], s["rows"][0][1], fmt(s["chi2"][1], "%.1f"), s["rows"][1][0], s["rows"][1][1]))


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; step two with the Z under the rule 'both muons have a global track'; data readings are not results", "smoke": SMOKE,
           "same_sign_factor": {"rule": KSS_RULE, "rule_and_dxy": KSS_DXY, "record": ND.KSS_Z}, "runs": {}}
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    chains = (chz, chj)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    pw = G.pair_pass(G.load_map(os.path.join(HERE, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"])
    w_plain = chz.w.clone()
    w_pass = w_plain * T64(pw)
    wn = w_plain.cpu().numpy()
    out["pass_weight"] = {"pairs": int(pw.size), "weighted_mean": float((wn * pw).sum() / wn.sum()), "min": float(pw.min()), "max": float(pw.max()),
                          "central_68_percent": [float(v) for v in np.quantile(pw, [0.16, 0.84])]}
    log("pass weight of the Z model: weighted mean %.4f, range %.4f to %.4f, central 68%% %s" % (out["pass_weight"]["weighted_mean"], pw.min(), pw.max(), fmt(out["pass_weight"]["central_68_percent"], "%.4f")))
    Rn, fields = out["runs"], {}
    jpath, fpath = os.path.join(HERE, "gt_run%s.json" % TAG), os.path.join(HERE, "gt_fields%s.npz" % TAG)
    if os.path.exists(jpath) and os.path.exists(fpath):                      # earlier calls: keep their runs
        Rn.update(json.load(open(jpath, encoding="utf-8"))["runs"])
        with np.load(fpath) as z:
            fields.update({n: z[n] for n in z.files})
    out["device"] = str(M.T64(np.zeros(1)).device)
    out["threads"] = int(torch.get_num_threads())
    SP.install("wide")

    def dump():
        json.dump(out, open(os.path.join(HERE, "gt_run%s.json" % TAG), "w", encoding="utf-8"), indent=1)

    def solve(tag, wi, zvar, kss):
        blocks = [ND.BlockD("Z", chain=chz, var=zvar), ND.BlockD("J", chain=chj, var="_rule")]
        data = [blocks[0].data(wi, kss=kss), blocks[1].data(wi)]
        x, s = ND.run(blocks, data, tag, log, iters=ITERS)
        s["J"] = FF.reading(blocks[1], x, data[1])
        s["rows"] = [[int(B.nrow), int(B.G)] for B in blocks]
        del blocks, data
        torch.cuda.empty_cache()
        return x, s

    def two_passes(name, wi, zvar, kss, weight):
        chz.w = w_pass if weight else w_plain
        for ch in chains:
            ch.mode = M.MAIN
            ch.set_split(True)
            ch.point(None)
        xa, sa = solve(name + " pass 1", wi, zvar, kss)
        moved = [ch.point(xa) for ch in chains]
        del xa
        x, s = solve(name, wi, zvar, kss)
        s["pass_1"] = {"est": sa["est"], "chi2": sa["chi2"], "pairs_whose_row_changed_before_pass_2": moved,
                       "largest_move_in_posterior_errors": float(np.max(np.abs(E(s) - E(sa)) / SD(s)))}
        s["config"] = {"window": ND.WNAME[wi], "z_data": zvar or "as on 2026-12-04", "same_sign_factor": kss, "pass_weight": bool(weight)}
        s["device"] = out["device"]
        Rn[name], fields[name.replace(".", "p")] = s, x.cpu().numpy()
        del x
        torch.cuda.empty_cache()
        log("   " + line(name, s) + "   (%.0f s)" % (time.time() - t0))
        dump()
        np.savez(fpath, **fields)

    for name in RUNS:
        wi, zvar, kss, weight = PLAN[name]
        two_passes(name, wi, zvar, ND.KSS_Z if kss is None else kss, weight)
    has = lambda *names: all(n in Rn for n in names)
    if SMOKE and has("record"):
        sm = json.load(open(os.path.join(SPD, "sp_data_smoke.json"), encoding="utf-8"))["runs"]["wide_n2.0"]
        kg = float(np.max(np.abs(E(Rn["record"]) - E(sm)) / SD(sm)))
        out["tests"] = {"KG2s": {"largest_difference_in_posterior_errors": kg, "pass": bool(kg < 1e-3)}}
        log("tests: " + json.dumps(out["tests"]))
    if not SMOKE:
        rec = json.load(open(os.path.join(SPD, "sp_data.json"), encoding="utf-8"))["runs"]
        T = out["tests"] = {}
        ro, rf, a, m = rec["wide_n2.0"], rec["wide_frozen"], Rn["record"], Rn["main_n2.0"]
        kg2 = float(np.max(np.abs(E(a) - E(ro)) / SD(ro)))
        T["KG2"] = {"largest_difference_in_posterior_errors": kg2, "pass": bool(kg2 < 1e-3)}
        mv = (E(m) - E(ro)) / SD(ro)
        dm = float(1e3 * (E(m)[0:8].mean() - E(ro)[0:8].mean()))
        T["PG1"] = {"scale_moves_in_the_records_errors": [float(v) for v in mv[0:8]], "move_of_the_mean_of_8_bins_1e-3": dm, "hit": bool(np.max(np.abs(mv[0:8])) < 1.5 and -0.08 <= dm <= 0.02)}
        dk, dl = k_inner(m) - k_inner(ro), float(1e3 * (E(m)[24:32].mean() - E(ro)[24:32].mean()))
        T["PG2"] = {"K_inner_move": dk, "L_mean_move_MeV": dl, "K_moves_in_errors": [float(v) for v in mv[16:24]], "L_moves_in_errors": [float(v) for v in mv[24:32]],
                    "hit": bool(abs(dk) < 0.003 and abs(dl) < 1.0)}
        fall = rf["chi2"][0][2] - Rn["main_frozen"]["chi2"][0][2]
        T["PG3"] = {"record": rf["chi2"][0][2], "rule": Rn["main_frozen"]["chi2"][0][2], "rows": Rn["main_frozen"]["rows"][0], "fall": fall, "hit": bool(fall >= 30.0)}
        per = m["chi2"][0][0] / m["rows"][0][0]
        T["PG4"] = {"chi2": m["chi2"][0][0], "rows": m["rows"][0][0], "per_row": per, "record_per_row": ro["chi2"][0][0] / a["rows"][0][0], "hit": bool(0.86 <= per <= 0.90)}
        d = lambda s: (E(s)[:40] - E(m)[:40]) / SD(m)[:40]
        dn = d(Rn["noweight"])
        T["PG5"] = {"largest": float(np.max(np.abs(dn))), "hit": bool(np.max(np.abs(dn)) < 0.2)}
        d15, d20 = d(Rn["kss1.5"]), d(Rn["kss2.0"])
        T["PG6"] = {"K_largest": [float(np.max(np.abs(d15[16:24]))), float(np.max(np.abs(d20[16:24])))], "scale_largest": [float(np.max(np.abs(d15[0:8]))), float(np.max(np.abs(d20[0:8])))],
                    "hit": bool(max(np.max(np.abs(d15[16:24])), np.max(np.abs(d20[16:24]))) < 1.0 and max(np.max(np.abs(d15[0:8])), np.max(np.abs(d20[0:8]))) < 0.3)}
        dd = d(Rn["dxy"])
        T["PG7"] = {"largest": float(np.max(np.abs(dd))), "hit": bool(np.max(np.abs(dd)) < 0.3)}
        dj = m["chi2"][1][2] - ro["chi2"][1][2]
        T["PG8"] = {"record": ro["chi2"][1][2], "rule": m["chi2"][1][2], "change": dj, "hit": bool(abs(dj) < 5.0)}
        log("tests: " + json.dumps(T))
    out["wall_s"] = time.time() - t0
    dump()
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
