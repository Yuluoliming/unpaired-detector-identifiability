# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the J/psi weights, fourth version.  Two changes to the third.

    w = b  x  S(pT before, |y| before)  x  T1[softer muon pT, harder muon pT, |y|]  x  T2[opening angle, |eta| of the harder muon]

 (1) S is continuous in |y|.  The spectrum is still fitted per |y| bin (seven bins), but a row gets ln S
     interpolated between the curves of the two neighbouring bins, the bins sitting at their weighted mean |y|;
     constant below the first node, continued linearly above the last (at most one bin width).
     Why: jpsi_cells_7_8*.py.  The weight was a staircase in |y| (0.3 wide), the spectrum is smooth; in the
     cells 7 and 8 that made the variance 0.5 to 0.7 of the data's error too large.  Halving the bins cured it but
     moved the forward cells (fewer pairs per bin).  T1 and T2 keep their bins: with S continuous they only have
     to carry what the efficiency does, which the known answer tests.
 (2) The data's signal.  It was "window minus 0.75 x sidebands" (a straight line through the sidebands).
     Decisions: 2026-11-27, item 4: the kinematic SHAPE of the background in the window is taken from the two
     sidebands and its TOTAL from the fitted background; 2026-11-28: the fitted background is the same-sign
     template, not the parabola.  So: window minus c(cell) x sidebands, with
         c(cell) = (background of the window from the same-sign template, k linear) / (pairs in the sidebands),
     per cell, from probes/2026-11-28_background_unified/ss_template.json.  (My reading of how the two decisions
     combine; shown to Ziqing with the two cross-checks below.)
     Cross-checks: c = 0.75 for every cell (the straight line); and the shape from the SAME-SIGN pairs of the
     window themselves, window minus k(cell) x same-sign window.  In the cells with a mean muon pT below 15 GeV
     k is 6.6 to 9.4 (few same-sign pairs), so that version is noisy.

step "known": pseudo-data set a, truths "plain" and "full" of jpsi_cells_7_8.py, through the kernel:
    third version (S a staircase, five |y| bins) ; fourth version with five |y| bins ; with seven (the candidate).
step "data": the candidate on the data with the three signal definitions; spectrum, tables, and after the kernel
    the mean mass and variance per cell of the cross-checks against the main one, in the data's errors.

Written before looking (2026-11-28, 18:30):
 V1  known answer, seven bins, S continuous: mean and variance of every cell within 0.32 for both truths.
     Probability 0.6.
 V2  with five bins it is not (some cell beyond 0.32): a straight line over 0.6 in |y| is too coarse.
     Probability 0.4.
 V3  data: the straight line (c = 0.75) against the main one moves no cell by more than 0.32 in mean or
     variance.  Probability 0.6.
 V4  data: the same-sign shape against the main one moves at least one cell by more than 0.32.  Probability 0.5.

usage: python -B jpsi_weights_v4.py known|data     (GPU)
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jpsi_cells_7_8 as J  # noqa: E402

W1, W2, V3, S5, GG, F, P2, CELLS, LINE = J.W1, J.W2, J.V3, J.S5, J.GG, J.F, J.P2, J.CELLS, J.LINE
H, P1 = S5.H, F.P1
Y5, Y7 = V3.Y5, V3.Y7
J_CELLS = (2, 3, 7, 8, 12, 13, 17, 18)
N_FIRST = 200000
ROUNDS = 200          # 40 in the first data run (16:46): the tables stopped at a move of 1e-3, not 1e-4


def nodes(M, w_step, Y, window=(2.95, 3.25)):
    """Weighted mean |y| (before radiation) of the model rows of each |y| bin: window, above the steps."""
    k = (w_step > 0) & (M["mass"] >= window[0]) & (M["mass"] < window[1])
    iy = S5.ybin(M["absy_pre"][k], Y)
    sw = np.bincount(iy, weights=w_step[k], minlength=len(Y) - 1)
    return np.bincount(iy, weights=w_step[k] * M["absy_pre"][k], minlength=len(Y) - 1) / sw


def s_rows(M, b, r, yc):
    """b x S with ln S interpolated in |y| between the bins' curves."""
    x, ay, ny = np.log(M["pt_pre"] / 30.0), M["absy_pre"], len(yc)
    j0 = np.clip(np.searchsorted(yc, ay, side="right") - 1, 0, ny - 2)
    f = np.clip((ay - yc[j0]) / (yc[j0 + 1] - yc[j0]), 0.0, 2.0)
    return b * np.exp(H.lns(r["par"], 0.0, x, j0) * (1.0 - f) + H.lns(r["par"], 0.0, x, j0 + 1) * f)


def chain4(D, M, b, Y, continuous=True, window=(2.95, 3.25)):
    agg_all = S5.aggregate(M, b, Y, window=window)
    kc = (S5.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (S5.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    r = S5.fit({k: v[kc] for k, v in agg_all.items()}, S5.data_hists(D, (D["mu_lo"] >= 8.5) & (D["mu_hi"] >= 13.5), Y), 14.0, 20.0, Y)
    m8 = W1.above(M)
    w0 = np.zeros(M["mass"].size)
    w0[m8] = S5.row_weights(W1.sub(M, m8), b[m8], r)
    yc = nodes(M, w0, Y, window)
    if continuous:
        w0[m8] = s_rows(W1.sub(M, m8), b[m8], r, yc)
    w, t1, t2, rounds, move, lost = W2.rake(D, M, w0, True, rounds=ROUNDS, window=window)
    return {"r": r, "yc": yc, "w": w, "t1": t1, "t2": t2, "rounds": rounds, "move": move, "lost": lost}


def table(ks, sets, truth_of, ref, sig, title):
    names = list(sets)
    print("\ncell | %s ; mean and variance in the data's errors, for: " % title + " ; ".join(names))
    out, worst = {}, {n: 0.0 for n in names}
    for i, c in enumerate(CELLS):
        if not (ref["weight"][i] > 0 and sig.get(c, 0) > 100):
            continue
        e_mean, e_var = np.sqrt(ref["var"][i] / sig[c]), np.sqrt((ref["m4c"][i] - ref["var"][i] ** 2) / sig[c])
        row = {}
        for n in names:
            tr = ks[truth_of(n)]
            row[n] = [float((ks[n]["mean"][i] - tr["mean"][i]) / e_mean), float((ks[n]["var"][i] - tr["var"][i]) / e_var)]
            worst[n] = max(worst[n], abs(row[n][0]), abs(row[n][1]))
        out[str(c)] = row
        print(" %4d | " % c + " ; ".join("%+.2f %+.2f" % tuple(row[n]) for n in names))
    print(" largest | " + " ; ".join("%.2f" % worst[n] for n in names) + "   line %.2f" % LINE)
    return out, worst


def setup():
    files = sorted(glob.glob(os.path.join(W1.DATA, "hi_*.bin")))
    M = W1.load(files[:100], "model_hi_000_100")
    b = (M["pt_pre"] / 30.0) ** 4
    D = P2.load_data()
    with open(os.path.join(HERE, "jpsi_weights.json"), encoding="utf-8") as f:
        sig = {int(k): v["data_signal"] for k, v in json.load(f)["check_1"]["cells"].items()}
    return files, M, b, D, sig


def known():
    files, M, b, D, sig = setup()
    B = W1.load(files[100:130], "pseudo_hi_100_130")
    n_data = D["w"][W1.above(D)].sum()
    m8 = W1.above(M)
    sets, res = {}, {"line": LINE, "fit": {}}
    for kind in ("plain", "full"):
        wb = J.truth(B, (B["pt_pre"] / 30.0) ** 4, kind)
        win = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
        Dk = W1.sub(B, win)
        Dk["w"] = wb[win] * (n_data / wb[win & W1.above(B)].sum())
        for name, Y, cont in (("third version (staircase, 5 bins)", Y5, False), ("continuous, 5 bins", Y5, True), ("continuous, 7 bins", Y7, True)):
            c = chain4(Dk, M, b, Y, cont)
            key = "%s | %s" % (kind, name)
            sets[key] = c["w"]
            res["fit"][key] = {"index_at_30": [float(v) for v in c["r"]["par"][:, 1]], "nodes": c["yc"].tolist(), "rounds": c["rounds"], "last_move": c["move"],
                               "T1_largest_step_in_y": float(t1_steps(c["t1"]))}
            print("%-46s tables: %d rounds, last move %.1e ; largest step of T1 between neighbouring |y| bins %.3f" % (key, c["rounds"], c["move"], res["fit"][key]["T1_largest_step_in_y"]), flush=True)
        sets["truth " + kind] = np.where(m8, J.truth(M, b, kind), 0.0)
    keep = np.flatnonzero(m8)[:W2.N_USE]
    GG.setup()
    ks = V3.kernel_stats(M, keep, sets, [74210901])
    found = {k: v for k, v in sets.items() if not k.startswith("truth")}
    res["cells"], res["worst_in_errors"] = table(ks, found, lambda n: "truth " + n.split(" | ")[0], ks["truth full"], sig, "known answer, chain minus truth")
    with open(os.path.join(HERE, "jpsi_weights_v4_known.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def t1_steps(t1):
    """Largest |ln ratio| of T1 between neighbouring |y| bins, over the (softer, harder) bins filled on both sides."""
    n = [len(e) - 1 for _, e in F.S3]
    t = t1.reshape(n)
    a, c = t[:, :, :-1], t[:, :, 1:]
    ok = (a > 0) & (c > 0)
    return np.max(np.abs(np.log(c[ok] / a[ok]))) if ok.any() else 0.0


def load_window(folder):
    """Pairs of a data set in the mass window (the half-MeV bins of P2.load_data), two muons, the twelve cells."""
    DK = P1.DK
    i = lambda a: int(round((a - DK.JLO) / DK.JW))
    out = {}
    for p in sorted(glob.glob(os.path.join(os.path.dirname(DK.PAIRS), folder, "part-*.npz"))):
        with np.load(p) as d:
            bj = np.floor((np.asarray(d["m"], dtype=np.float64) - DK.JLO) / DK.JW).astype(np.int64)
            pre = (bj >= i(2.95)) & (bj < i(3.25)) & (np.asarray(d["nMuon"]) == 2)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
        dv = P1.derived(v)
        ok = np.isin(dv["cell"], P1.ONIA)
        for k, x in dv.items():
            out.setdefault(k, []).append(x[ok])
    return {k: np.concatenate(x) for k, x in out.items()}


def data():
    t0 = time.time()
    files, M, b, D, sig = setup()
    with open(os.path.join(os.path.dirname(HERE), "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["J"]
    d8 = W1.above(D)
    c_cell, k_cell = np.full(20, 0.75), np.zeros(20)
    print("cell | pairs in the window, in the sidebands (above the steps) | background share of the window (template) | c | k")
    for c in J_CELLS:
        n_win, n_sb = float(((D["w"] > 0) & d8 & (D["cell"] == c)).sum()), float(((D["w"] < 0) & d8 & (D["cell"] == c)).sum())
        c_cell[c] = sst[str(c)]["share_k_linear"] * n_win / n_sb
        k_cell[c] = sst[str(c)]["share_k_linear"] / sst[str(c)]["SS_over_OS"]
        print(" %3d | %8.0f %8.0f | %.4f | %.4f | %.3f   (window count of the template probe: %.0f)" % (c, n_win, n_sb, sst[str(c)]["share_k_linear"], c_cell[c], k_cell[c], sst[str(c)]["OS_window"]))
    keys = ("mu_lo", "mu_hi", "pt", "absy", "dphi", "abs_eta_hi", "cell", "w")
    D_main = {k: D[k] for k in keys}
    D_main["w"] = np.where(D["w"] < 0, -c_cell[D["cell"]], D["w"])
    D_line = {k: D[k] for k in keys}
    SS = load_window("dimuon_pairs_ss_v1")
    SS["w"] = -k_cell[SS["cell"]]
    win = D["w"] > 0
    D_ss = {k: np.concatenate([D[k][win], SS[k]]) for k in keys}
    print("same-sign pairs in the window, twelve cells: %d ; above the steps: %d" % (SS["w"].size, int(W1.above(SS).sum())))
    sets, res, chains = {}, {"c_per_cell": {str(c): float(c_cell[c]) for c in J_CELLS}, "k_per_cell": {str(c): float(k_cell[c]) for c in J_CELLS}}, {}
    for name, DD in (("main (sideband shape, template total)", D_main), ("straight line (c = 0.75)", D_line), ("same-sign shape", D_ss)):
        c = chain4(DD, M, b, Y7, True)
        chains[name], sets[name] = c, c["w"]
        r = c["r"]
        dd8 = W1.above(DD)
        res[name] = {"signal": float(DD["w"][dd8].sum()), "index_at_30": [float(v) for v in r["par"][:, 1]], "chi2": float(r["chi2"]), "ndf": int(r["bins"] - r["parameters"]),
                     "rounds": c["rounds"], "last_move": c["move"], "T1_largest_step_in_y": float(t1_steps(c["t1"])), "lost": c["lost"]}
        print("%-40s signal %.0f ; chi2 %.0f / %d ; index at 30: %s ; tables: %d rounds, last move %.1e ; largest |y| step of T1 %.3f" % (
            name, res[name]["signal"], r["chi2"], r["bins"] - r["parameters"], " ".join("%.2f" % v for v in r["par"][:, 1]), c["rounds"], c["move"], res[name]["T1_largest_step_in_y"]), flush=True)
    m8 = W1.above(M)
    keep = np.flatnonzero(m8)[:W2.N_USE]
    GG.setup()
    ks = V3.kernel_stats(M, keep, sets, [74210901])
    main = "main (sideband shape, template total)"
    others = {k: v for k, v in sets.items() if k != main}
    res["cells"], res["worst_in_errors"] = table(ks, others, lambda n: main, ks[main], sig, "the data: cross-check minus main")
    c = chains[main]
    r = c["r"]
    np.savez(os.path.join(HERE, "jpsi_weight_recipe_v4.npz"), par=r["par"], e1=r["e1"], e2=r["e2"], y_edges=Y7, y_nodes=c["yc"], x_low=H.XL, T1=c["t1"], T2=c["t2"],
             T1_edges_mu_lo=np.asarray(F.S3[0][1], dtype=np.float64), T1_edges_mu_hi=np.asarray(F.S3[1][1], dtype=np.float64), T1_edges_absy=np.asarray(F.S3[2][1], dtype=np.float64),
             T2_edges_dphi=W2.E_D, T2_edges_abs_eta_hi=W2.E_H, base_power=4.0, base_pt=30.0, steps=np.array([8.0, 13.0]), cells=np.array(J_CELLS),
             c_per_cell=np.array([c_cell[x] for x in J_CELLS]), check_weights_first_rows=c["w"][:N_FIRST])
    res["seconds"] = float(time.time() - t0)
    with open(os.path.join(HERE, "jpsi_weights_v4.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"known": known, "data": data}[sys.argv[1]]()
