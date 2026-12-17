# -*- coding: utf-8 -*-
"""U4 (radiation) and U5 (gun kinematics) of the Upsilon-offset probe (probe; one implementation; sandbox numbers).
Label: probe; one implementation; sandbox numbers.  Written 2026-12-08.  Needs uo_dump.py's dumps and uo_data.py's events.

U4  Rebuild the 1S template with weight x (1 + f) for the pairs whose GENERATED mass (after radiation) is more than 3 MeV
    below the pole (ho_common.POLES), f = +0.2 and -0.2 (and 0 as a control), refit ("Ups|weighted", N; the other two
    lines untouched; the pair-pT weights are re-derived inside the fit as always).  Same for the J/psi template and its own
    fit ("Jpsi|rule, SS all", N: data under the rule, all same-sign pairs as background template).
    Reported: delta(f), d(delta)/df = (delta(+0.2) - delta(-0.2))/0.4 for each; net = [dU/df - 0.93 dJ/df] x 0.2.
    Extra (not asked): the same with all three Upsilon lines re-weighted.
U5  Reweight the 1S model inside each cell to the data's distributions (cell by cell):
      window            m0 +- 2 sigma68 on the reconstructed mass (sigma68 of the cell's final weighted 1S template)
      data distribution OS pairs in the window minus (fitted background in the window, shape = same-sign pairs in the window)
                        minus (fitted 2S, 3S contributions in the window, shape = their model pairs); fitted yields from the
                        baseline fixed fit (the stored fit)
      model distribution  the 1S pairs of the dump, weight w x (the stored pair-pT weight of the pair's reconstructed pair-pT class)
      variables (reconstructed, so that data and model are on the same footing)
        (i)  |y| of the pair, 10 bins of 0.24 from 0 to 2.4 (beyond: last bin)
        (ii) soft-muon pT x hard-muon pT: soft edges 8 10 12 15 20 30 inf, hard edges 13 16 20 25 35 50 inf (6 x 6)
        (iii) both: the product of the two factors, each from the unweighted distribution (one pass)
      factor = data/model (both normalised to the same total); bins with fewer than 30 data pairs in the window keep factor 1;
      negative data signal clipped at 0.
    The new 1S template is the histogram of w x factor over ALL masses of the cell (cell row x pair-pT class x fine mass), then the
    fit runs exactly as the stored one (pair-pT weights re-derived).  Known answers: U5-KA1 unit factors give the stored template
    (1e-9); U5-KA2 data := the model's own window distribution re-weighted by a known |y| function g = 1 + 0.2 (|y| - 1) returns
    factors that undo g to within 2 percent where the bin holds at least 1000 model pairs.
U4-KA   my copy of the build reproduces the stored J/psi fit: |delta diff| < 0.01 (1e-4) and |s diff| < 1e-4 (Jpsi|rule, SS all, N).

Predictions (requester's, copied verbatim; see uo_fit.py for all)
PU-e: U4's net effect for a 20 % change is below 0.25 in absolute value (0.75).
PU-f: U5 moves delta by less than 0.3 (0.7).
PU-g: after U1 to U5 more than half of +1.11 is still unexplained (0.55).
usage: python -B uo_u4u5.py -> uo_u4u5_results.json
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
MU = 0.1056583745
YE = np.linspace(0.0, 2.4, 11)
SE = np.array([8, 10, 12, 15, 20, 30, 1e9], float)
HE = np.array([13, 16, 20, 25, 35, 50, 1e9], float)
MIN_DATA = 30


def pair_y(pt1, e1, pt2, e2):
    en = np.sqrt((pt1 * np.cosh(e1)) ** 2 + MU ** 2) + np.sqrt((pt2 * np.cosh(e2)) ** 2 + MU ** 2)
    pz = pt1 * np.sinh(e1) + pt2 * np.sinh(e2)
    return 0.5 * np.log((en + pz) / (en - pz))


def load_dump(line):
    z = np.load(os.path.join(C.CACHE_UO, "dump_%s.npz" % line))
    return {k: z[k] for k in z.files}


def make_hist(D, wnew, nrow, nf, ed):
    """[2, nrow, NPT, nf] histogram (sum w, sum w^2) of the dumped pairs with weights wnew, as ni_model.fill."""
    ipt = np.clip(np.searchsorted(H.PTE, D["ptp"], side="right") - 1, 0, H.NPT - 1)
    im = np.clip(np.searchsorted(ed, D["mrec"], side="right") - 1, 0, nf - 1)
    flat = (D["b"].astype(np.int64) * H.NPT + ipt) * nf + im
    n = nrow * H.NPT * nf
    return np.stack([np.bincount(flat, weights=wnew, minlength=n).reshape(nrow, H.NPT, nf),
                     np.bincount(flat, weights=wnew * wnew, minlength=n).reshape(nrow, H.NPT, nf)])


def fit_one(ex, name, lines, osd, ssd, M, hov, region, weight_pt):
    B = C.build2(lines, osd, ssd, M, hov=hov, region=region, weight_pt=weight_pt)
    tasks = [("base", name, c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]) for c, d in B["cells"].items()]
    cells = {}
    for nm, c, out in ex.map(C.work, tasks):
        cells[str(c)] = out
    excl = C.excluded(cells)
    d = C.combine_cells(cells, "delta1e4", "err_delta1e4", exclude=excl)
    s = C.combine_cells(cells, "s", "err_s", exclude=excl)
    print("%-44s excl %-6s delta %+6.3f +- %.3f   s %.4f +- %.4f" % (name, ",".join(excl) or "-", d["mean"], d["err"], s["mean"], s["err"]), flush=True)
    return {"excluded_cells": excl, "combined_delta1e4": d, "combined_s": s, "cells": cells}, B


def u4(ex, res):
    out = {}
    # ---- Upsilon
    M = C.load_M()
    D0 = np.load(os.path.join(H.HERE, "ho_data.npz"))
    dumps = {l: load_dump(l) for l in C.UPS}
    ed = H.edges("Ups", fine=True)
    nf, nrow = ed.size - 1, len(M["Y1S"]["cells"])
    share = {}
    for f in (0.0, 0.2, -0.2):
        for tag, which in (("1S", ["Y1S"]), ("all lines", C.UPS)):
            if f == 0.0 and tag == "all lines":
                continue
            hov = {}
            for l in which:
                Dl = dumps[l]
                fac = np.where(Dl["mgen"] < C.POLE[l] - 0.003, 1.0 + f, 1.0)
                hov[l] = make_hist(Dl, Dl["w"] * fac, nrow, nf, ed)
                share[l] = float(Dl["w"][Dl["mgen"] < C.POLE[l] - 0.003].sum() / Dl["w"].sum())
            r, _ = fit_one(ex, "U4 Upsilon %s f=%+.1f" % (tag, f), C.UPS, D0["Ups_os"], D0["Ups_ss"], M, hov, "Ups", True)
            out["Ups|%s|%+.1f" % (tag, f)] = r
    # ---- J/psi
    Dn = np.load(os.path.join(C.NI_DIR, "ni_data.npz"))
    MJ = {"Jpsi": C.load_model("Jpsi")}
    dj = load_dump("Jpsi")
    edj = H.edges("Jpsi", fine=True)
    nfj, nrj = edj.size - 1, len(MJ["Jpsi"]["cells"])
    st = C.stored_fit()["configurations"]["Jpsi|rule, SS all"]["variants"]["N"]
    for f in (0.0, 0.2, -0.2):
        fac = np.where(dj["mgen"] < C.POLE["Jpsi"] - 0.003, 1.0 + f, 1.0)
        share["Jpsi"] = float(dj["w"][dj["mgen"] < C.POLE["Jpsi"] - 0.003].sum() / dj["w"].sum())
        r, _ = fit_one(ex, "U4 J/psi f=%+.1f" % f, ["Jpsi"], Dn["Jpsi_os"], Dn["Jpsi_ss_all"], MJ, {"Jpsi": make_hist(dj, dj["w"] * fac, nrj, nfj, edj)}, "Jpsi", False)
        out["Jpsi|%+.1f" % f] = r
    k0 = out["Jpsi|+0.0"]
    dd = k0["combined_delta1e4"]["mean"] - st["combined_delta1e4"]["mean"]
    ds = k0["combined_s"]["mean"] - st["combined_s"]["mean"]
    out["U4-KA"] = {"delta_diff": dd, "s_diff": ds, "pass": bool(abs(dd) < 0.01 and abs(ds) < 1e-4), "stored_delta": st["combined_delta1e4"]["mean"], "stored_s": st["combined_s"]["mean"]}
    print("U4-KA (J/psi baseline vs stored): delta diff %.2e, s diff %.2e -> %s" % (dd, ds, "PASS" if out["U4-KA"]["pass"] else "FAIL"), flush=True)
    k1 = out["Ups|1S|+0.0"]
    kcheck = res["baseline"]["combined_delta1e4"]["mean"]
    out["U4-control_Ups_f0_equals_baseline"] = {"delta_diff": k1["combined_delta1e4"]["mean"] - kcheck}
    g = lambda key: (out[key + "|+0.2"]["combined_delta1e4"]["mean"] - out[key + "|-0.2"]["combined_delta1e4"]["mean"]) / 0.4
    ge = lambda key: float(np.hypot(out[key + "|+0.2"]["combined_delta1e4"]["err"], out[key + "|-0.2"]["combined_delta1e4"]["err"]) / 0.4)
    dU, dJ, dUall = g("Ups|1S"), g("Jpsi"), g("Ups|all lines")
    out["derivatives"] = {"dDelta_Upsilon_dF": dU, "dDelta_Jpsi_dF": dJ, "dDelta_Upsilon_all_lines_dF": dUall,
                          "net_for_0.2_1S_only": 0.2 * (dU - 0.93 * dJ), "net_for_0.2_all_Upsilon_lines": 0.2 * (dUall - 0.93 * dJ),
                          "weight_share_below_pole_minus_3MeV": share}
    print("U4: dU/df %+.3f, dJ/df %+.3f -> net for 20%% = %+.3f (1S only); all lines %+.3f; shares %s" % (
        dU, dJ, out["derivatives"]["net_for_0.2_1S_only"], out["derivatives"]["net_for_0.2_all_Upsilon_lines"], json.dumps(share)), flush=True)
    return out


def windowed(B0, c):
    """Baseline fixed fit of cell c: the pieces U5 needs."""
    d = B0["cells"][c]
    f0 = HF.fit_fixed(d["os"], d["ss"], B0["fe"], d["T"], d["T2"], d["poles"], B0["de"], B0["x"])
    sig = HF.sigma68(B0["fe"], d["T"][0])
    q = lambda p: np.interp(p, np.cumsum(d["T"][0]) / d["T"][0].sum(), B0["fe"][1:])
    sig = 0.5 * (q(0.841345) - q(0.158655))
    inw = np.abs(B0["centres"] - C.POLE["Y1S"]) < 2.0 * sig
    return {"f0": f0, "sigma": sig, "inw": inw, "Bw": float(f0["bkg"][inw].sum()), "leak": [float((f0["p"][l] * f0["tm"][l])[inw].sum()) for l in (1, 2)], "fw": d["fw"]}


def tables(v_os, v_ss, v_leaks, v_mod, w_mod, Bw, leaks, shape):
    """Data-signal and model histograms of one variable (flattened bin index arrays given)."""
    n = int(np.prod(shape))
    cnt = lambda idx, w=None: np.bincount(idx, weights=w, minlength=n).astype(float)
    os_h = cnt(v_os)
    ss_h = cnt(v_ss)
    bkg = Bw * ss_h / max(ss_h.sum(), 1.0)
    leak = sum(L * (cnt(i, w) / max(w.sum(), 1e-30)) for L, (i, w) in zip(leaks, v_leaks))
    sig = np.clip(os_h - bkg - leak, 0.0, None)
    mod = cnt(v_mod, w_mod)
    return sig, mod, os_h


def u5(ex, res, B0):
    D0 = np.load(os.path.join(H.HERE, "ho_data.npz"))
    M = C.load_M()
    ev = np.load(os.path.join(C.CACHE_UO, "ups_events.npz"))
    E = {k: {c: ev["%s_%s" % (k, c)] for c in ("cell", "m", "pt1", "eta1", "pt2", "eta2")} for k in ("os", "ss")}
    dumps = {l: load_dump(l) for l in C.UPS}
    cells_list = [int(c) for c in M["Y1S"]["cells"]]
    ed = H.edges("Ups", fine=True)
    nf, nrow = ed.size - 1, len(cells_list)
    ipt_of = lambda D: np.clip(np.searchsorted(H.PTE, D["ptp"], side="right") - 1, 0, H.NPT - 1)
    out = {"cells": {}}
    # per-pair variables of the model lines
    var = {}
    for l, D in dumps.items():
        pt_s, pt_h = np.minimum(D["pp"], D["pn"]), np.maximum(D["pp"], D["pn"])
        y = np.abs(pair_y(D["pp"], D["ep"].astype(float), D["pn"], D["en"].astype(float)))
        var[l] = {"iy": np.clip(np.digitize(y, YE) - 1, 0, 9), "i2": (np.clip(np.digitize(pt_s, SE) - 1, 0, 5) * 6 + np.clip(np.digitize(pt_h, HE) - 1, 0, 5)),
                  "ipt": ipt_of(D)}
    f_y, f_2 = {}, {}
    ka2 = {"max_dev_from_undoing": 0.0, "note": "first version of this check divided a quantity by itself (tautological) and read 0.0000; replaced by this sampling recovery test before any result was used"}
    rng_ka = np.random.default_rng(20261209)
    for c in C.CELLS:
        row = cells_list.index(c)
        q = windowed(B0, c)
        win_m = lambda D: np.abs(D["mrec"] - C.POLE["Y1S"]) < 2.0 * q["sigma"]
        wts = {}
        for li, l in enumerate(C.UPS):
            D = dumps[l]
            sel = (D["b"] == row) & win_m(D)
            wts[l] = (sel, D["w"] * np.array(q["fw"][l])[var[l]["ipt"]])
        # data events of this cell in the window
        de = {}
        for k in ("os", "ss"):
            e = E[k]
            s = (e["cell"] == c) & (np.abs(e["m"] - C.POLE["Y1S"]) < 2.0 * q["sigma"])
            ys = np.abs(pair_y(e["pt1"][s], e["eta1"][s], e["pt2"][s], e["eta2"][s]))
            ps, ph = np.minimum(e["pt1"][s], e["pt2"][s]), np.maximum(e["pt1"][s], e["pt2"][s])
            de[k] = {"iy": np.clip(np.digitize(ys, YE) - 1, 0, 9), "i2": np.clip(np.digitize(ps, SE) - 1, 0, 5) * 6 + np.clip(np.digitize(ph, HE) - 1, 0, 5)}
        for key, shape in (("iy", (10,)), ("i2", (36,))):
            leaks_in = [(var[l][key][wts[l][0]], wts[l][1][wts[l][0]]) for l in ("Y2S", "Y3S")]
            sig, mod, os_h = tables(de["os"][key], de["ss"][key], leaks_in, var["Y1S"][key][wts["Y1S"][0]], wts["Y1S"][1][wts["Y1S"][0]], q["Bw"], q["leak"], shape)
            mod_n = mod * (sig.sum() / mod.sum())
            fac = np.where((os_h >= MIN_DATA) & (mod_n > 0), sig / np.where(mod_n > 0, mod_n, 1.0), 1.0)
            (f_y if key == "iy" else f_2)[c] = fac
            out["cells"].setdefault(str(c), {})[key] = {"factor": fac.tolist(), "data_signal": sig.tolist(), "model": mod_n.tolist(), "os_counts": os_h.tolist(),
                                                        "pairs_with_factor_1": int((os_h < MIN_DATA).sum())}
            if key == "iy":      # U5-KA2 (a real recovery test): data := 2,000,000 model window pairs drawn with probability w x g(|y|)
                yc = 0.5 * (YE[1:] + YE[:-1])
                g = 1.0 + 0.2 * (yc - 1.0)
                ii = np.nonzero(wts["Y1S"][0])[0]
                pr = wts["Y1S"][1][ii] * g[var["Y1S"][key][ii]]
                draw = rng_ka.choice(ii.size, size=2_000_000, p=pr / pr.sum())
                sig_k, mod_k, _ = tables(var["Y1S"][key][ii][draw], np.zeros(0, np.int64), [], var["Y1S"][key][ii], wts["Y1S"][1][ii], 0.0, [], shape)
                fac_k = sig_k / (mod_k * (sig_k.sum() / mod_k.sum()))
                g_n = g / (np.sum(mod_k * g) / mod_k.sum())
                nbig = np.bincount(var["Y1S"][key][ii], minlength=10)
                dev = np.abs(fac_k / g_n - 1.0)[nbig >= 1000]
                ka2["max_dev_from_undoing"] = max(ka2["max_dev_from_undoing"], float(dev.max()) if dev.size else 0.0)
        out["cells"][str(c)]["sigma68_GeV"] = float(q["sigma"])
        out["cells"][str(c)]["Bw"], out["cells"][str(c)]["leak_2S_3S"] = q["Bw"], q["leak"]
    ka2["pass"] = bool(ka2["max_dev_from_undoing"] < 0.02)
    out["U5-KA2"] = ka2
    # ---- templates
    D1 = dumps["Y1S"]
    rowc = np.array(cells_list)[D1["b"].astype(int)]
    def factor_arrays(which):
        f = np.ones(D1["w"].size)
        for c in C.CELLS:
            m = rowc == c
            if which in ("y", "both"):
                f[m] *= f_y[c][var["Y1S"]["iy"][m]]
            if which in ("pt2d", "both"):
                f[m] *= f_2[c][var["Y1S"]["i2"][m]]
        return f
    ones = make_hist(D1, D1["w"], nrow, nf, ed)
    z0 = M["Y1S"]["h"]["N"]
    ka1 = [float(np.abs(ones[k] - z0[k]).max() / z0[k].max()) for k in (0, 1)]
    out["U5-KA1"] = {"largest_relative_difference": ka1, "pass": bool(max(ka1) < 1e-9)}
    print("U5-KA1 %s; U5-KA2 max deviation %.4f %s" % (out["U5-KA1"]["pass"], ka2["max_dev_from_undoing"], ka2["pass"]), flush=True)
    base = res["baseline"]["combined_delta1e4"]
    out["fits"] = {}
    for which, name in (("y", "(i) pair |y|"), ("pt2d", "(ii) soft x hard pT"), ("both", "(iii) both")):
        fa = factor_arrays(which)
        hov = {"Y1S": make_hist(D1, D1["w"] * fa, nrow, nf, ed)}
        r, _ = fit_one(ex, "U5 " + name, C.UPS, D0["Ups_os"], D0["Ups_ss"], M, hov, "Ups", True)
        r["change_in_delta"] = r["combined_delta1e4"]["mean"] - base["mean"]
        r["change_in_s"] = r["combined_s"]["mean"] - res["baseline"]["combined_s"]["mean"]
        r["weights_effect"] = {"mean_factor": float(np.average(fa, weights=D1["w"])), "rms_log_factor": float(np.sqrt(np.average(np.log(np.clip(fa, 1e-3, None)) ** 2, weights=D1["w"])))}
        out["fits"][name] = r
        print("   change in delta %+.3f, in s %+.4f" % (r["change_in_delta"], r["change_in_s"]), flush=True)
    return out


def main():
    t0 = time.time()
    res = json.load(open(os.path.join(HERE, "uo_fit_results.json"), encoding="utf-8"))
    D0 = np.load(os.path.join(H.HERE, "ho_data.npz"))
    M = C.load_M()
    B0 = C.build2(C.UPS, D0["Ups_os"], D0["Ups_ss"], M)
    results = {"label": "probe; one implementation; sandbox numbers"}
    with ProcessPoolExecutor(NW) as ex:
        results["U4"] = u4(ex, res)
        json.dump(results, open(os.path.join(HERE, "uo_u4u5_results.json"), "w", encoding="utf-8"), indent=1, default=float)
        results["U5"] = u5(ex, res, B0)
    results["wall_s"] = time.time() - t0
    json.dump(results, open(os.path.join(HERE, "uo_u4u5_results.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
