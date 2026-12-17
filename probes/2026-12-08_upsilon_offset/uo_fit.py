# -*- coding: utf-8 -*-
"""MAIN SCRIPT of the Upsilon-offset probe: U0 (known answer), U2 (window statistic), U3 (fit variants).
Label: probe; one implementation; sandbox numbers (not results).  Written 2026-12-08.

Asks: why does the predicted Upsilon(1S) peak sit about 1.1e-4 (relative) below the data's?  The stored reading is
ni_fit_results.json -> "Ups|weighted" -> variant N: delta = +1.11 +- 0.31 (1e-4), s = 0.9958 +- 0.0037.
(U1, pole masses, is uo_u1.py; U4 radiation and U5 gun kinematics are uo_u4u5.py; both carry the same predictions.)

Known answers (gate the rest; written before the first real run)
  U0      the stored templates and data, through the copies of the build/fit in uo_common.py, give |difference of the
          combined delta| < 0.01 (1e-4 units) and |difference of the combined s| < 1e-4 for "Ups|weighted", N.
          (also reported: the largest per-cell differences, and the fixed-fit background and line curves against the stored ones)
  U2-KA   the window statistic on pseudo-data drawn from the model itself shifted by +1.0e-4 reads back 1.0 within 2
          standard errors.  Literal reading, written before the run: |mean over 300 Poisson replicas of the combined
          reading - 1.0| < 2 x (the combined statistical error of one replica).  The window of fixed width truncates the
          peak, so the statistic's response to a shift is below 1 (variance of the truncated peak over its
          untruncated variance: about 0.55 at 1.5 sigma68, 0.77 at 2, 0.91 at 2.5 for a Gaussian); the raw reading is
          judged, the response (read from the noise-free expectation) and the response-corrected reading are reported.
  U3f-KA  see uo_data.py (the histograms of dimuon_dxy_v1 equal the stored ones; it passed before this script ran).

Tests (each variant of U3 changes ONE thing in the stored fit; the Upsilon pair-pT weights are re-derived inside each)
  U2  per cell, the mean mass in the window m0 +- n sigma68 (n = 1.5, 2, 2.5; sigma68 of the cell's final weighted 1S
      template, 16 to 84 percent points at 0.158655 / 0.841345; bins whose centre is inside), data minus the fixed fit's
      background and 2S/3S lines, against the model's 1S template alone binned the same way.  (data - model)/m0 in 1e-4.
  U3a only 1S, fit range [m0-0.45, m0+0.25] GeV (bins with centres inside)
  U3b background k quadratic in mass (also in the pair-pT weighting fits)
  U3c one delta per line (1S, 2S, 3S) and a common s: the three deltas are reported
  U3d s fixed to 1 (delta only; its error has no s marginalisation)
  U3e data bin width doubled (0.02 -> 0.04 GeV)
  U3f data restricted to pairs with BOTH muons having a global track (dxy > -900), OS and SS pairs both restricted
      (SS extracted with impact parameters, uo_data.py); U3f2: OS restricted, SS all (the stored template)

Predictions (written by the requester before any of this was run; copied verbatim)
PU-a: U1's expected contribution is between +0.10 and +0.20 (probability 0.85).
PU-b: U2 at n = 2 gives a combined offset between +0.6 and +1.6 (0.6).
PU-c: each of U3 (a), (b), (d), (e) moves delta by less than 0.35 (0.6); in (c) the three lines' deltas agree within 2 combined errors (0.6).
PU-d: U3 (f) moves delta by less than 0.25 (0.7).
PU-e: U4's net effect for a 20 % change is below 0.25 in absolute value (0.75).
PU-f: U5 moves delta by less than 0.3 (0.7).
PU-g: after U1 to U5 more than half of +1.11 is still unexplained (0.55).

usage: python -B uo_fit.py     -> uo_fit_results.json, log
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import uo_common as C  # noqa: E402

H, HF = C.H, C.HF
sys.stdout.reconfigure(encoding="utf-8")
NW = int(os.environ.get("UO_WORKERS", "12"))
M0 = C.POLE["Y1S"]


def run_config(ex, name, B, mode):
    tasks = [(mode, name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]) for c, d in B["cells"].items()]
    got = {}
    for nm, c, out in ex.map(C.work, tasks):
        got[str(c)] = out
    return got


def summarize(name, cells, multi=False):
    ex_ = C.excluded(cells)
    s = {"excluded_cells": ex_, "cells": cells}
    if multi:
        s["combined_delta1e4_by_line"] = {l: C.combine_cells(cells, "deltas1e4", "err_deltas1e4", idx=i, exclude=ex_) for i, l in enumerate(("Y1S", "Y2S", "Y3S"))}
        s["combined_delta1e4"] = s["combined_delta1e4_by_line"]["Y1S"]
    else:
        s["combined_delta1e4"] = C.combine_cells(cells, "delta1e4", "err_delta1e4", exclude=ex_)
    if all(r["err_s"] == 0.0 for r in cells.values()):          # s fixed (U3d): nothing to combine
        s["combined_s"] = {"mean": 1.0, "err": 0.0, "chi2": 0.0, "ndf": 0}
    else:
        s["combined_s"] = C.combine_cells(cells, "s", "err_s", exclude=ex_)
    s["sum_fixed_chi2"] = float(sum(r["fixed_chi2"] for r in cells.values()))
    s["sum_chi2_closure"] = float(sum(r["chi2"] for r in cells.values()))
    d, e = s["combined_delta1e4"], s["combined_s"]
    print("%-34s excl %-9s delta %+6.3f +- %.3f (chi2 %5.1f/%d)  s %.4f +- %.4f   fixed chi2 %.1f" % (
        name, ",".join(ex_) or "-", d["mean"], d["err"], d["chi2"], d["ndf"], e["mean"], e["err"], s["sum_fixed_chi2"]), flush=True)
    return s


# ------------------------------------------------------------------ U2
def sigma68_exact(fe, fh):
    c = np.cumsum(fh) / fh.sum()
    q = lambda p: np.interp(p, c, fe[1:])
    return 0.5 * (q(0.841345) - q(0.158655))


def stat_one(os_, ss, bkg, leak, k, tm1, t2_1, centres, m0, sig, n):
    inw = np.abs(centres - m0) < n * sig
    S = (os_ - bkg - leak)[inw]
    c = centres[inw]
    mean_d = float((c * S).sum() / S.sum())
    var_i = os_[inw] + (k[inw] ** 2) * ss[inw]
    err_d = float(np.sqrt(((c - mean_d) ** 2 * var_i).sum()) / S.sum())
    T = tm1[inw]
    mean_m = float((c * T).sum() / T.sum())
    err_m = float(np.sqrt(((c - mean_m) ** 2 * t2_1[inw]).sum()) / T.sum())
    return {"delta1e4": 1e4 * (mean_d - mean_m) / m0, "err_data_1e4": 1e4 * err_d / m0, "err_model_1e4": 1e4 * err_m / m0,
            "err_1e4": 1e4 * np.hypot(err_d, err_m) / m0, "mean_data_GeV": mean_d, "mean_model_GeV": mean_m, "n_bins": int(inw.sum()),
            "signal_in_window": float(S.sum())}


def combine_rows(rows):
    return HF.combine([r["delta1e4"] for r in rows], [r["err_1e4"] for r in rows])


def u2(B0):
    fe, de, x, centres = B0["fe"], B0["de"], B0["x"], B0["centres"]
    out = {"n": {}, "ka": {}}
    prep = {}
    for c, d in B0["cells"].items():
        f0 = HF.fit_fixed(d["os"], d["ss"], fe, d["T"], d["T2"], d["poles"], de, x)
        p = f0["p"]
        k = p[3] + p[4] * x
        sig = sigma68_exact(fe, d["T"][0])
        tm = f0["tm"]
        prep[c] = {"f0": f0, "k": k, "sig": sig, "tm": tm, "p": p, "leak": p[1] * tm[1] + p[2] * tm[2], "bkg": f0["bkg"]}
    rng = np.random.default_rng(20261208)
    for n in (1.5, 2.0, 2.5):
        rows = {}
        for c, d in B0["cells"].items():
            q = prep[c]
            rows[str(c)] = {**stat_one(d["os"], d["ss"], q["bkg"], q["leak"], q["k"], q["tm"][0] / q["tm"][0].sum(), d["T2"][0] / 1.0, centres, M0, q["sig"], n),
                            "sigma68_GeV": float(q["sig"])}
        comb = combine_rows(list(rows.values()))
        out["n"][str(n)] = {"cells": rows, "combined": comb}
        print("U2 n=%.1f: combined (data-model)/m0 = %+.3f +- %.3f (1e-4)  chi2 %.1f/%d" % (n, comb["mean"], comb["err"], comb["chi2"], comb["ndf"]), flush=True)
        # ---- known answer: pseudo-data from the model shifted by +1e-4
        expv, reps = [], []
        R = 300
        for r in range(R + 1):
            rr = []
            for c, d in B0["cells"].items():
                q = prep[c]
                L = q["p"].size - 2
                tm_s = np.vstack([HF.morph(fe, d["T"][l], d["poles"][l], 1e-4, 1.0, de) for l in range(3)])
                mu_t = q["p"][:3] @ tm_s + q["bkg"]
                leak_t = q["p"][1] * tm_s[1] + q["p"][2] * tm_s[2]
                pseudo = mu_t if r == 0 else rng.poisson(mu_t).astype(float)
                rr.append(stat_one(pseudo, d["ss"], q["bkg"], leak_t, q["k"], q["tm"][0] / q["tm"][0].sum(), d["T2"][0], centres, M0, q["sig"], n))
            cm = combine_rows(rr)
            (expv if r == 0 else reps).append(cm)
        mean_rep = float(np.mean([a["mean"] for a in reps]))
        sd_rep = float(np.std([a["mean"] for a in reps], ddof=1))
        se1 = float(np.mean([a["err"] for a in reps]))
        resp = expv[0]["mean"] / 1.0
        out["ka"][str(n)] = {"expectation_reading": expv[0]["mean"], "expectation_error": expv[0]["err"], "poisson_mean_of_readings": mean_rep,
                             "poisson_sd_of_readings": sd_rep, "typical_error_of_one_replica": se1, "replicas": R,
                             "response": resp, "pass_literal": bool(abs(mean_rep - 1.0) < 2 * se1),
                             "data_reading_response_corrected": {"mean": comb["mean"] / resp, "err": comb["err"] / resp}}
        print("  U2-KA n=%.1f: expectation %.3f, mean of %d replicas %.3f (sd %.3f, error of one %.3f): %s; response %.3f -> corrected data reading %+.3f +- %.3f" % (
            n, expv[0]["mean"], R, mean_rep, sd_rep, se1, "PASS" if out["ka"][str(n)]["pass_literal"] else "FAIL", resp,
            comb["mean"] / resp, comb["err"] / resp), flush=True)
    return out


def main():
    t0 = time.time()
    D0 = np.load(os.path.join(H.HERE, "ho_data.npz"))
    M = C.load_M()
    st = C.stored_fit()["configurations"]["Ups|weighted"]
    res = {"label": "probe; one implementation; sandbox numbers", "stored": {"combined_delta1e4": st["variants"]["N"]["combined_delta1e4"],
                                                                                 "combined_s": st["variants"]["N"]["combined_s"]}}
    osd, ssd = D0["Ups_os"], D0["Ups_ss"]
    with ProcessPoolExecutor(NW) as ex:
        # ---- U0
        B0 = C.build2(C.UPS, osd, ssd, M)
        g0 = run_config(ex, "base", B0, "base")
        s0 = summarize("U0 baseline (my copy)", g0)
        sd, ss_ = st["variants"]["N"]["combined_delta1e4"], st["variants"]["N"]["combined_s"]
        cellsto = st["variants"]["N"]["cells"]
        worst_d = max(abs(g0[k]["delta1e4"] - cellsto[k]["delta1e4"]) for k in g0)
        worst_s = max(abs(g0[k]["s"] - cellsto[k]["s"]) for k in g0)
        fw_diff = max(abs(np.array(B0["cells"][int(c)]["fw"][l]) - np.array(st["fw"][c][l])).max() for c in st["fw"] for l in C.UPS)
        cur = C.stored_curves()
        ci = st["index"]
        curve_diff = 0.0
        for c, d in B0["cells"].items():
            f0 = HF.fit_fixed(d["os"], d["ss"], B0["fe"], d["T"], d["T2"], d["poles"], B0["de"], B0["x"])
            curve_diff = max(curve_diff, float(np.abs(f0["bkg"] - cur["%d|N|%d|bkg" % (ci, c)]).max()),
                             float(np.abs(f0["mu"] - cur["%d|N|%d|mu" % (ci, c)]).max()))
        dd = s0["combined_delta1e4"]["mean"] - sd["mean"]
        ds = s0["combined_s"]["mean"] - ss_["mean"]
        res["U0"] = {"combined_delta1e4_new": s0["combined_delta1e4"], "combined_s_new": s0["combined_s"], "difference_delta1e4": dd, "difference_s": ds,
                     "largest_cell_difference_delta1e4": worst_d, "largest_cell_difference_s": worst_s, "largest_fw_difference": float(fw_diff),
                     "largest_curve_difference_counts": curve_diff, "pass": bool(abs(dd) < 0.01 and abs(ds) < 1e-4)}
        print("U0: delta diff %.2e, s diff %.2e, fw diff %.1e, curves diff %.1e -> %s" % (dd, ds, fw_diff, curve_diff, "PASS" if res["U0"]["pass"] else "FAIL"), flush=True)
        json.dump(res, open(os.path.join(HERE, "uo_fit_results.json"), "w", encoding="utf-8"), indent=1, default=float)
        if not res["U0"]["pass"]:
            print("U0 FAILED: stop")
            return
        res["baseline"] = s0
        # ---- U2
        res["U2"] = u2(B0)
        res["U2"]["pass_ka_all"] = bool(all(v["pass_literal"] for v in res["U2"]["ka"].values()))
        # ---- U3
        V = {}
        ed = H.edges("Ups")
        cen = 0.5 * (ed[1:] + ed[:-1])
        i0 = int(np.nonzero(cen >= M0 - 0.45)[0][0])
        i1 = int(np.nonzero(cen <= M0 + 0.25)[0][-1]) + 1
        Ba = C.build2(["Y1S"], osd, ssd, M, binsel=(i0, i1))
        V["U3a only 1S, range"] = summarize("U3a only 1S, range", run_config(ex, "a", Ba, "base"))
        V["U3a only 1S, range"]["range_bins"] = [i0, i1, float(ed[i0]), float(ed[i1])]
        Bb = C.build2(C.UPS, osd, ssd, M, fitfn=C.fit_fixed_q)
        V["U3b k quadratic"] = summarize("U3b k quadratic", run_config(ex, "b", Bb, "quad"))
        V["U3c delta per line"] = summarize("U3c delta per line", run_config(ex, "c", B0, "multi"), multi=True)
        V["U3d s fixed to 1"] = summarize("U3d s fixed to 1", run_config(ex, "d", B0, "sfix"))
        Be = C.build2(C.UPS, osd, ssd, M, dk=2)
        V["U3e bin width doubled"] = summarize("U3e bin width doubled", run_config(ex, "e", Be, "base"))
        Dn = np.load(os.path.join(HERE, "uo_data_hists.npz"))
        Bf = C.build2(C.UPS, Dn["os_both_global"], Dn["ss_both_global"], M)
        V["U3f both muons global (OS, SS)"] = summarize("U3f both global (OS and SS)", run_config(ex, "f", Bf, "base"))
        Bf2 = C.build2(C.UPS, Dn["os_both_global"], Dn["ss_all"], M)
        V["U3f2 both global OS, SS all"] = summarize("U3f2 both global OS, SS all", run_config(ex, "f2", Bf2, "base"))
        Bf0 = C.build2(C.UPS, Dn["os_all"], Dn["ss_all"], M)
        V["U3f0 control: new histograms, no restriction"] = summarize("U3f0 control (no restriction)", run_config(ex, "f0", Bf0, "base"))
    base = s0["combined_delta1e4"]
    b0cells = g0
    for k, v in V.items():
        v["change_in_delta"] = v["combined_delta1e4"]["mean"] - base["mean"]
        v["change_in_s"] = v["combined_s"]["mean"] - s0["combined_s"]["mean"]
        v["approx_error_of_change"] = float(np.sqrt(abs(v["combined_delta1e4"]["err"] ** 2 - base["err"] ** 2)))
    # supplementary (not among the written tests): the change over a common set of cells, so that an excluded cell or a
    # contaminated high-|eta| cell does not masquerade as a change of the method
    low = ["2", "3", "7", "8", "12"]
    for k, v in V.items():
        for tag, keys in (("cells_2_3_7_8_12", low), ("same_cells_as_variant", [c for c in b0cells if c not in v["excluded_cells"]])):
            cb = HF.combine([b0cells[c]["delta1e4"] for c in keys], [b0cells[c]["err_delta1e4"] for c in keys])
            if "deltas1e4" in v["cells"][keys[0]]:
                cv = HF.combine([v["cells"][c]["deltas1e4"][0] for c in keys], [v["cells"][c]["err_deltas1e4"][0] for c in keys])
            else:
                cv = HF.combine([v["cells"][c]["delta1e4"] for c in keys], [v["cells"][c]["err_delta1e4"] for c in keys])
            v["supplement_" + tag] = {"cells": keys, "baseline": cb["mean"], "variant": cv["mean"], "change": cv["mean"] - cb["mean"], "variant_err": cv["err"]}
    res["U3"] = V
    res["wall_s"] = time.time() - t0
    json.dump(res, open(os.path.join(HERE, "uo_fit_results.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("changes of delta: " + "; ".join("%s %+.3f" % (k.split(" ")[0], v["change_in_delta"]) for k, v in V.items()))
    c3 = V["U3c delta per line"]["combined_delta1e4_by_line"]
    for k, v in V.items():
        print("  supplement %-42s low-|eta| cells change %+.3f; same cells as variant %+.3f" % (k, v["supplement_cells_2_3_7_8_12"]["change"], v["supplement_same_cells_as_variant"]["change"]))
    print("U3c deltas: " + ", ".join("%s %+.2f +- %.2f" % (l, c3[l]["mean"], c3[l]["err"]) for l in c3))
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
