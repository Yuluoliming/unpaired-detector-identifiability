# -*- coding: utf-8 -*-
"""Probe, attempt 2 (sandbox seeds; numbers not to be quoted): the spectrum before radiation as a smooth curve.

What attempt 1 (spectrum_fit.py) showed, and what is changed here:
 - the mass readings were right in the known answer (bias about 0.01 MeV), but the local index zigzagged from one
   segment to the next and the first segment was the least reliable one;
 - the continuation below the plateau took its slope from that first segment, so on the data the mean mass moved
   by 0.026 MeV between the plateau choices (8.5, 13.5) and (11, 16);
 - on the data the index jumps to 7.5-9 above 64 GeV, which looks like lost efficiency for close muons.
Change: ln S = s0 - n0 x - c x^2 / 2 with x = ln(pT / 30 GeV), per |y| bin, fitted to the plateau counts between
L + H - 0.5 and 64 GeV (weighted least squares on the log of data over model, iterated).  Two continuations below
the fitted range: "continue" the curve, or "freeze" the index at its value at the lower end.  Neither can be right
by construction, so the known answer has two worlds: truth "a" (the curve goes on, as in attempt 1) and truth "c"
(the index is frozen below 24 GeV).

Written before looking (2026-11-27, 23:45):
 Q1  known answer, (9, 14): fitted index at 30 and at 50 GeV within 0.15 of the truth in each |y| bin; chi2/ndf < 2.
 Q2  truth a: "continue" is within 0.008 MeV of "true spectrum + step 4" (paired); "freeze" is high by 0.005 to 0.03.
 Q3  truth c: "freeze" within 0.008 MeV; "continue" low by 0.005 to 0.03.
 Q4  truth a, "continue": largest minus smallest over the four plateau choices below 0.008 MeV.
 Q5  data: largest minus smallest over the four plateau choices below 0.012 MeV, for each continuation.
 Q6  data: "continue" minus "freeze" between -0.03 and 0 MeV.
 Q7  data: chi2/ndf of the curve below 3 in each |y| bin for (9, 14).
 Q8  data: this reference ((9, 14), freeze) minus the reference of attempt 1: below 0.02 MeV in absolute value.
 Q9  data, cell by cell: "continue" minus "freeze" below 0.05 MeV in absolute value in every cell;
     "rows as generated (index 3)" minus the reference negative in every cell, between -0.30 and -0.08 MeV.

usage: python -B spectrum_fit2.py ka|data <folder with the .bin files>
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spectrum_fit as F  # noqa: E402

P1, P2, q = F.P1, F.P2, F.q
X0, TOP = 30.0, 64.0
MARGINS = ((8.5, 13.5), (9.0, 14.0), (10.0, 15.0), (11.0, 16.0))


def load_gun(folder, name):
    """As F.load_gun, plus the cell of each row."""
    cache = os.path.join(folder, name + "_derived_v2.npz")
    if os.path.exists(cache):
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    out = {}
    for tag, _, nfile in F.PARTS:
        files = sorted(glob.glob(os.path.join(folder, "%s_%s_*.bin" % (name, tag))))
        assert len(files) == nfile, (name, tag, len(files))
        for p in files:
            a = np.fromfile(p, dtype=np.float32).reshape(-1, 16).astype(np.float64)
            v = {k: a[:, i] for i, k in enumerate(F.COLS16)}
            ok = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4) & (v["m"] >= 2.60) & (v["m"] < 3.55)
            v = {k: x[ok] for k, x in v.items()}
            d = P1.derived(v)
            ok = np.isin(d["cell"], P1.ONIA)
            keep = {"pt": d["pt"], "absy": d["absy"], "cos": d["cos"], "mu_lo": d["mu_lo"], "mu_hi": d["mu_hi"], "mass": v["m"], "cell": d["cell"],
                    "fsr": (v["n_fsr_gamma"] > 0).astype(np.float64), "pt_pre": v["pt_onium"], "absy_pre": np.abs(v["y_onium"])}
            for k, x in keep.items():
                out.setdefault(k, []).append(x[ok])
    out = {k: np.concatenate(x) for k, x in out.items()}
    np.savez(cache, **out)
    return out


class Quad:
    def __init__(self, par, y_edges, p_low, mode):
        self.par, self.y_edges, self.p_low, self.mode = np.array(par, dtype=np.float64), np.asarray(y_edges), p_low, mode

    def with_mode(self, mode):
        return Quad(self.par, self.y_edges, self.p_low, mode)

    def index_at(self, p):
        return self.par[:, 1] + self.par[:, 2] * np.log(p / X0)

    def lns(self, p, absy):
        ny = len(self.y_edges) - 1
        yb = np.clip(np.searchsorted(self.y_edges, absy, side="right") - 1, 0, ny - 1)
        s0, n0, c = self.par[yb, 0], self.par[yb, 1], self.par[yb, 2]
        x = np.log(p / X0)
        v = s0 - n0 * x - 0.5 * c * x * x
        if self.mode == "freeze":
            xl = np.log(self.p_low / X0)
            lo = x < xl
            v[lo] = (s0 - n0 * xl - 0.5 * c * xl * xl - (n0 + c * xl) * (x - xl))[lo]
        return v


def lns_true_c(p, absy):
    """Truth "c": as F.lns_true above 24 GeV, the index frozen below."""
    pc = np.maximum(p, 24.0)
    return F.lns_true(pc, absy) - F.index_true(24.0, absy) * np.log(p / pc)


def fit_quad(D, M, b, L, H, y_edges, top=TOP, n_iter=100):
    edges = F.make_edges(L + H - 0.5)
    edges = edges[edges <= top + 1e-9]
    ny = len(y_edges) - 1
    # Added after the first run on the data: with top = 110 a bin had a sideband-subtracted count below zero and the
    # logarithm gave nan.  Stop at the first bin with fewer than 300 signal pairs in any |y| bin, as attempt 1 did.
    sel0 = (D["mu_lo"] >= L) & (D["mu_hi"] >= H)
    k0 = np.searchsorted(edges, D["pt"][sel0], side="right") - 1
    j0 = np.clip(np.searchsorted(y_edges, D["absy"][sel0], side="right") - 1, 0, ny - 1)
    ok0 = (k0 >= 0) & (k0 < len(edges) - 1)
    d0 = np.bincount((j0 * (len(edges) - 1) + k0)[ok0], weights=D["w"][sel0][ok0], minlength=ny * (len(edges) - 1)).reshape(ny, -1)
    good = np.all(d0 >= 300.0, axis=0)
    if not good.all():
        edges = edges[:int(np.argmin(good)) + 1]
    nk = len(edges) - 1

    def index(d, sel):
        k = np.searchsorted(edges, d["pt"][sel], side="right") - 1
        j = np.clip(np.searchsorted(y_edges, d["absy"][sel], side="right") - 1, 0, ny - 1)
        ok = (k >= 0) & (k < nk)
        return (j * nk + k)[ok], ok

    sel_d = (D["mu_lo"] >= L) & (D["mu_hi"] >= H)
    idx_d, okd = index(D, sel_d)
    wd = D["w"][sel_d][okd]
    dk = np.bincount(idx_d, weights=wd, minlength=ny * nk).reshape(ny, nk)
    ek = np.sqrt(np.bincount(idx_d, weights=wd ** 2, minlength=ny * nk).reshape(ny, nk)) / dk
    sel_m = (M["mass"] >= 2.95) & (M["mass"] < 3.25) & (M["mu_lo"] >= L) & (M["mu_hi"] >= H)
    idx_m, okm = index(M, sel_m)
    rows = np.flatnonzero(sel_m)[okm]
    p, ay, bb = M["pt_pre"][rows], M["absy_pre"][rows], b[rows]
    xk = np.log(np.sqrt(edges[1:] * edges[:-1]) / X0)
    basis = np.stack([np.ones(nk), -xk, -0.5 * xk * xk], axis=1)
    spec = Quad(np.tile([0.0, 4.7, 0.0], (ny, 1)), y_edges, edges[0], "continue")
    chi2, it = None, 0
    for it in range(1, n_iter + 1):
        mk = np.bincount(idx_m, weights=bb * np.exp(spec.lns(p, ay)), minlength=ny * nk).reshape(ny, nk)
        r = np.log(dk / mk)
        step = np.zeros((ny, 3))
        for j in range(ny):
            w = 1.0 / ek[j] ** 2
            step[j] = np.linalg.solve(basis.T @ (basis * w[:, None]), basis.T @ (w * r[j]))
        spec.par += step
        chi2 = np.sum((r / ek) ** 2, axis=1)
        if np.max(np.abs(step[:, 1:])) < 1e-7:
            break
    info = {"L": L, "H": H, "fit_range_GeV": [q(edges[0], 4), q(edges[-1], 4)], "bins": nk, "iterations": it,
            "chi2_per_y_bin": [q(x, 4) for x in chi2], "ndf": nk - 3, "index_at_30": [q(x) for x in spec.index_at(30.0)],
            "index_at_50": [q(x) for x in spec.index_at(50.0)], "index_at_lower_end": [q(x) for x in spec.index_at(edges[0])],
            "curvature": [q(x) for x in spec.par[:, 2]], "largest_pull": q(np.max(np.abs(r / ek)), 3),
            "bin_centres_GeV": [q(X0 * np.exp(x), 4) for x in xk], "pulls": [[q(x, 3) for x in row] for row in r / ek]}
    return spec, info


def per_cell(M, wa, wb):
    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25)
    out = {}
    for c in P1.ONIA:
        m = win & (M["cell"] == c)
        x = 1000.0 * M["mass"][m]
        out[int(c)] = float(np.sum(wa[m] * x) / wa[m].sum() - np.sum(wb[m] * x) / wb[m].sum())
    return out


def line(name, r, pair=None, truth=None):
    s = "  %-40s mean %9.4f  var %7.2f  below %.4f" % (name, r["mean"], r["variance"], r["below"])
    if truth is not None:
        s += " | minus truth %+.4f +- %.4f" % (r["mean"] - truth["mean"], np.hypot(r["emean"], truth["emean"]))
    if pair is not None:
        s += " | paired %+.4f +- %.4f (var %+.2f)" % pair
    print(s)
    out = {"mean": q(r["mean"], 9), "variance": q(r["variance"], 5), "below": q(r["below"], 4)}
    if pair is not None:
        out["paired_to_reference"] = [q(pair[0], 3), q(pair[1], 2), q(pair[2], 3)]
    return out


def run_ka(folder):
    A, B = load_gun(folder, "A"), load_gun(folder, "B")
    bA, bB = F.base_weight(A["pt_pre"]), F.base_weight(B["pt_pre"])
    res = {}
    for world, lns_t, version in (("truth_a_trigger_a", F.lns_true, "a"), ("truth_c_trigger_a", lns_true_c, "a"), ("truth_a_trigger_b", F.lns_true, "b")):
        print("\n================ known answer: %s ================" % world)
        wb = bB * np.exp(lns_t(B["pt_pre"], B["absy_pre"])) * F.trigger(B["mu_lo"], B["mu_hi"], version)
        winb = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
        D = {k: x[winb] for k, x in B.items()}
        D["w"] = wb[winb]
        truth = F.readings(B, wb)
        step4 = F.Step4(D, A)
        w_ref, _ = step4(bA * np.exp(lns_t(A["pt_pre"], A["absy_pre"])))
        out = {"reference_true_spectrum_step4": line("true spectrum + step 4 (reference)", F.readings(A, w_ref), truth=truth)}
        t30 = [F.index_true(30.0, y) for y in (0.3, 0.9, 1.8)]
        t50 = [F.index_true(50.0, y) for y in (0.3, 0.9, 1.8)]
        print("  truth index at 30: %s ; at 50: %s (at |y| 0.3, 0.9, 1.8)" % (" ".join("%.2f" % x for x in t30), " ".join("%.2f" % x for x in t50)))
        for (L, H) in MARGINS:
            spec, info = fit_quad(D, A, bA, L, H, F.Y3)
            print(" (%g, %g): range %s, chi2 %s / %d, index at 30: %s ; at 50: %s ; at lower end: %s" % (
                L, H, info["fit_range_GeV"], info["chi2_per_y_bin"], info["ndf"], info["index_at_30"], info["index_at_50"], info["index_at_lower_end"]))
            for mode in ("continue", "freeze"):
                w, _ = step4(bA * np.exp(spec.with_mode(mode).lns(A["pt_pre"], A["absy_pre"])))
                info[mode] = line("   %s" % mode, F.readings(A, w), F.paired(A, w, w_ref), truth)
            out["fit_L%g_H%g" % (L, H)] = info
        res[world] = out
    with open(os.path.join(HERE, "spectrum_fit2_ka.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def run_data(folder):
    A, B = load_gun(folder, "A"), load_gun(folder, "B")
    M = {k: np.concatenate([A[k], B[k]]) for k in A}
    b = F.base_weight(M["pt_pre"], copies=2)
    D = P2.load_data()
    step4 = F.Step4(D, M)
    res, specs = {}, {}
    for (L, H) in MARGINS:
        spec, info = fit_quad(D, M, b, L, H, F.Y3)
        specs[(L, H)] = spec
        res["fit_L%g_H%g" % (L, H)] = info
        print(" (%g, %g): range %s, chi2 %s / %d, largest pull %.1f, index at 30: %s ; at 50: %s ; at lower end: %s ; curvature %s" % (
            L, H, info["fit_range_GeV"], info["chi2_per_y_bin"], info["ndf"], info["largest_pull"], info["index_at_30"], info["index_at_50"],
            info["index_at_lower_end"], info["curvature"]))
    wts = {}
    for (L, H), spec in specs.items():
        for mode in ("continue", "freeze"):
            wts[(L, H, mode)], _ = step4(b * np.exp(spec.with_mode(mode).lns(M["pt_pre"], M["absy_pre"])))
    ref = wts[(9.0, 14.0, "freeze")]
    print("\n== readings after step 4; paired = minus the reference (9, 14), freeze ==")
    for key, w in wts.items():
        res["fit_L%g_H%g" % key[:2]][key[2]] = line("(%g, %g) %s" % key, F.readings(M, w), None if w is ref else F.paired(M, w, ref))
    others = {}
    s1, _ = F.fit_spec(D, M, b, 9.0, 14.0, F.Y3)
    others["attempt_1_reference"], _ = step4(b * np.exp(s1.lns(M["pt_pre"], M["absy_pre"])))
    spec_top, info_top = fit_quad(D, M, b, 9.0, 14.0, F.Y3, top=110.0)
    print(" curve fitted up to 110 GeV: chi2 %s / %d, index at 50: %s" % (info_top["chi2_per_y_bin"], info_top["ndf"], info_top["index_at_50"]))
    res["fit_L9_H14_up_to_110"] = info_top
    others["curve_fitted_up_to_110_freeze"], _ = step4(b * np.exp(spec_top.with_mode("freeze").lns(M["pt_pre"], M["absy_pre"])))
    for n in (3.0, 4.7):
        others["pure_power_law_%g" % n], _ = step4(b * np.exp(F.lns_power(n)(M["pt_pre"], M["absy_pre"])))
    for name, w in others.items():
        res[name] = line(name, F.readings(M, w), F.paired(M, w, ref))
    print("\n== cell by cell: mean mass in the window minus the reference (MeV) ==")
    cells = {}
    for name, w in (("continue_minus_freeze_9_14", wts[(9.0, 14.0, "continue")]), ("freeze_11_16", wts[(11.0, 16.0, "freeze")]),
                    ("freeze_8.5_13.5", wts[(8.5, 13.5, "freeze")]), ("pure_power_law_3", others["pure_power_law_3"]), ("pure_power_law_4.7", others["pure_power_law_4.7"])):
        d = per_cell(M, w, ref)
        cells[name] = {str(k): q(v, 3) for k, v in d.items()}
        print("  %-28s " % name + " ".join("%+.3f" % d[c] for c in sorted(d)))
    # the data's own error of the mean mass per cell, for scale (window pairs only, no background treatment)
    rd = F.readings  # noqa: F841
    res["cell_by_cell_minus_reference_MeV"] = cells
    with open(os.path.join(HERE, "spectrum_fit2_data.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"ka": run_ka, "data": run_data}[sys.argv[1]](sys.argv[2])
