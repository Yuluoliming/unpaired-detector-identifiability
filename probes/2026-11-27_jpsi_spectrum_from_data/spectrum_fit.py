# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): fix the J/psi pT spectrum BEFORE radiation from the data.

Why: a gun sample weighted to the data matches the data only AFTER radiation; how many pairs came down from a
higher pT depends on the spectrum before radiation (probe of 2026-11-27: about 0.07 MeV of window mean mass per
unit of the power-law index).  The trigger shapes the data below the two muon steps (8 and 13 GeV), and it acts on
the muons after radiation, so there the data's own spectrum is not the spectrum that matters.

Method tried here (attempt 1):
 1. Gun sample with a known spectrum g (two parts, pT^-3 from 9 and from 20 GeV); it stores the J/psi pT and y
    before the decay.  Any spectrum S is a weight S(pT_before)/g(pT_before).
 2. "Plateau" pairs: softer muon >= L, harder muon >= H, with L, H above the steps.  There the trigger is taken
    as flat, so data = S x radiation x acceptance, and the gun models the last two.  ln S is piecewise linear in
    ln pT (knots at bin centres of pair pT, per |y| bin); the knot values are moved until the gun reproduces the
    data's plateau counts.
 3. Below the first knot S is continued with the slope of the first segment (+ a tilt, to see what it costs).
 4. All selected rows (also below the steps) are then weighted to the data in (softer muon pT, harder muon pT,
    |y|), which takes up the trigger; readings: window mean mass, variance, share below the window.

Known answer ("ka"): sample B is given a spectrum I chose (local index 3.8 + 0.3|y| + 1.86 ln(pT/22), times
1 - 0.15 y^2) and a made-up trigger (steps at 8 and 13 GeV with floors; version b adds a 10% slow rise above the
steps), and plays the data.  Sample A is the model.  Different seeds.

Written before looking (2026-11-27, 23:20):
 K0  A with the true spectrum and the true trigger, minus B: mean mass within 2.5 sigma (the two samples agree).
 K1  true spectrum + step 4: |mean mass - truth| < 0.03 MeV (step 4 takes up the trigger without a bias).
 K2  no spectrum (rows as generated, index 3) + step 4: mean mass - truth between -0.20 and -0.05 MeV.
 K3  fitted spectrum, (L, H) = (9, 14), three |y| bins: local index within 0.3 of the truth at every segment
     between 26 and 60 GeV; paired difference to "true spectrum + step 4" below 0.02 MeV in absolute value.
 K4  tilt of the continuation by +-1: paired difference below 0.02 MeV; by +-2: below 0.04 MeV.
 K5  trigger version b (slow rise): local index off by less than 0.4; paired difference below 0.03 MeV.
 K6  one |y| bin instead of three: paired difference below 0.02 MeV.
Written before looking, for the data ("data"):
 D1  mean local index of the fitted S between 26 and 80 GeV is between 4.7 and 6.0 (steeper than the 4.67 of the
     selected pairs, because the acceptance rises with pT), and the local index rises with pT.
 D2  (L, H) = (10, 15) against (9, 14): local index differs by less than 0.4 above 28 GeV; paired difference of
     the mean mass below 0.02 MeV.
 D3  fitted spectrum against a pure power law 4.7: paired difference of the mean mass below 0.06 MeV.
 D4  tilt +-1: paired difference below 0.02 MeV.
 D5  decay angle among plateau pairs (not used anywhere): model over data within 5% for |cos| < 0.5.

usage: python -B spectrum_fit.py ka|data <folder with the .bin files>
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-27_jpsi_weighting"))
import weight_probe2 as P2  # noqa: E402

P1 = P2.P1
COLS16 = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum", "pt_onium", "y_onium")
PARTS = (("lo", 9.0, 4), ("hi", 20.0, 12))      # tag, ptMin, files; each file is 1e6 generated J/psi
POW, PTMAX, NEV = 3.0, 150.0, 1.0e6
S3 = P2.SCHEMES["S3_mulo_muhi_absy"]
Y3 = np.array([0.0, 0.6, 1.2, 2.4])
Y1 = np.array([0.0, 2.4])


def q(v, d=4):
    return float("{:.{}g}".format(float(v), d))


def load_gun(folder, name):
    cache = os.path.join(folder, name + "_derived.npz")
    if os.path.exists(cache):
        with np.load(cache) as z:
            return {k: z[k] for k in z.files}
    out = {}
    for tag, _, nfile in PARTS:
        files = sorted(glob.glob(os.path.join(folder, "%s_%s_*.bin" % (name, tag))))
        assert len(files) == nfile, (name, tag, len(files))
        for p in files:
            a = np.fromfile(p, dtype=np.float32).reshape(-1, 16).astype(np.float64)
            v = {k: a[:, i] for i, k in enumerate(COLS16)}
            ok = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4) & (v["m"] >= 2.60) & (v["m"] < 3.55)
            v = {k: x[ok] for k, x in v.items()}
            d = P1.derived(v)
            ok = np.isin(d["cell"], P1.ONIA)
            keep = {"pt": d["pt"], "absy": d["absy"], "cos": d["cos"], "mu_lo": d["mu_lo"], "mu_hi": d["mu_hi"], "mass": v["m"],
                    "fsr": (v["n_fsr_gamma"] > 0).astype(np.float64), "pt_pre": v["pt_onium"], "absy_pre": np.abs(v["y_onium"])}
            for k, x in keep.items():
                out.setdefault(k, []).append(x[ok])
    out = {k: np.concatenate(x) for k, x in out.items()}
    np.savez(cache, **out)
    return out


def base_weight(pt_pre, copies=1):
    """1 / (density of generated J/psi in pT before the decay), up to a constant."""
    g = np.zeros_like(pt_pre)
    for _, pmin, nfile in PARTS:
        norm = (POW - 1) / (pmin ** (1 - POW) - PTMAX ** (1 - POW))
        g += np.where(pt_pre >= pmin * (1 - 1e-6), copies * nfile * NEV * norm * pt_pre ** (-POW), 0.0)
    return 1.0e6 / g


class Spec:
    """ln S piecewise linear in ln pT, per |y| bin; straight continuation outside the knots."""

    def __init__(self, xk, s, y_edges, tilt=0.0):
        self.xk, self.s, self.y_edges, self.tilt = np.asarray(xk), np.array(s, dtype=np.float64), np.asarray(y_edges), tilt

    def with_tilt(self, tilt):
        return Spec(self.xk, self.s, self.y_edges, tilt)

    def lns(self, p, absy):
        x = np.log(p)
        ny = len(self.y_edges) - 1
        yb = np.clip(np.searchsorted(self.y_edges, absy, side="right") - 1, 0, ny - 1)
        out = np.empty(x.size)
        xk = self.xk
        for j in range(ny):
            m = yb == j
            s, xx = self.s[j], x[m]
            v = np.interp(xx, xk, s)
            lo, hi = xx < xk[0], xx > xk[-1]
            v[lo] = s[0] - (-(s[1] - s[0]) / (xk[1] - xk[0]) + self.tilt) * (xx[lo] - xk[0])
            v[hi] = s[-1] + (s[-1] - s[-2]) / (xk[-1] - xk[-2]) * (xx[hi] - xk[-1])
            out[m] = v
        return out

    def slopes(self):
        return -np.diff(self.s, axis=1) / np.diff(self.xk)


def lns_power(n):
    return lambda p, absy: -n * np.log(p)


def lns_true(p, absy):
    x = np.log(p / 22.0)
    return -((3.8 + 0.3 * absy) * x + 0.93 * x * x) + np.log(1.0 - 0.15 * absy * absy)


def index_true(p, absy):
    return 3.8 + 0.3 * absy + 1.86 * np.log(p / 22.0)


def trigger(mu_lo, mu_hi, version):
    t = lambda z: 0.5 * (1.0 + np.tanh(z))
    e = (0.05 + 0.95 * t((mu_lo - 8.0) / 0.12)) * (0.15 + 0.85 * t((mu_hi - 13.0) / 0.15))
    if version == "b":
        e = e * (1 - 0.10 * np.exp(-np.clip(mu_lo - 8.0, 0, None) / 4.0)) * (1 - 0.10 * np.exp(-np.clip(mu_hi - 13.0, 0, None) / 6.0))
    return e


def make_edges(first):
    e = [first]
    while e[-1] * 1.10 < 50.0:
        e.append(e[-1] * 1.10)
    for x in (56.0, 64.0, 80.0, 110.0):
        if x > e[-1] * 1.08:
            e.append(x)
    return np.array(e)


def fit_spec(D, M, b, L, H, y_edges, n_iter=200, tol=1e-6, min_count=300.0):
    edges = make_edges(L + H - 0.5)
    ny = len(y_edges) - 1

    def index(d, sel):
        k = np.searchsorted(edges, d["pt"][sel], side="right") - 1
        j = np.clip(np.searchsorted(y_edges, d["absy"][sel], side="right") - 1, 0, ny - 1)
        return k, j

    sel_d = (D["mu_lo"] >= L) & (D["mu_hi"] >= H)
    kd, jd = index(D, sel_d)
    wd = D["w"][sel_d]
    nk = len(edges) - 1
    okd = (kd >= 0) & (kd < nk)
    dk = np.bincount((jd * nk + kd)[okd], weights=wd[okd], minlength=ny * nk).reshape(ny, nk)
    good = np.all(dk >= min_count, axis=0)
    nk_use = int(np.argmin(good)) if not good.all() else nk          # stop at the first bin that is too empty
    edges = edges[:nk_use + 1]
    nk = nk_use
    okd = (kd >= 0) & (kd < nk)
    idx_d = (jd * nk + kd)[okd]
    dk = np.bincount(idx_d, weights=wd[okd], minlength=ny * nk).reshape(ny, nk)
    ek = np.sqrt(np.bincount(idx_d, weights=wd[okd] ** 2, minlength=ny * nk).reshape(ny, nk)) / dk

    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25)
    sel_m = win & (M["mu_lo"] >= L) & (M["mu_hi"] >= H)
    km, jm = index(M, sel_m)
    okm = (km >= 0) & (km < nk)
    rows = np.flatnonzero(sel_m)[okm]
    idx_m = (jm * nk + km)[okm]
    p, ay, bb = M["pt_pre"][rows], M["absy_pre"][rows], b[rows]
    xk = np.log(np.sqrt(edges[1:] * edges[:-1]))
    spec = Spec(xk, np.tile(-4.7 * xk, (ny, 1)), y_edges)
    worst, it = np.inf, 0
    for it in range(1, n_iter + 1):
        mk = np.bincount(idx_m, weights=bb * np.exp(spec.lns(p, ay)), minlength=ny * nk).reshape(ny, nk)
        r = np.log(dk / mk)
        worst = float(np.max(np.abs(r)))
        if worst < tol:
            break
        spec.s += (1.0 if it == 1 else 0.8) * r
    eslope = np.hypot(ek[:, 1:], ek[:, :-1]) / np.diff(xk)
    info = {"L": L, "H": H, "y_edges": [float(x) for x in y_edges], "pair_pt_edges": [q(x, 5) for x in edges], "knots_GeV": [q(np.exp(x), 5) for x in xk],
            "segment_centres_GeV": [q(np.exp(0.5 * (xk[i] + xk[i + 1])), 5) for i in range(nk - 1)],
            "local_index": [[q(x) for x in row] for row in spec.slopes()], "local_index_error_from_data": [[q(x, 2) for x in row] for row in eslope],
            "iterations": it, "largest_log_ratio_left": q(worst, 2), "plateau_data": q(dk.sum(), 8), "plateau_model_rows": int(rows.size)}
    return spec, info


def readings(M, w):
    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25)
    x, ww = 1000.0 * M["mass"][win], w[win]
    mean = np.sum(ww * x) / ww.sum()
    return {"mean": mean, "emean": np.sqrt(np.sum(ww ** 2 * (x - mean) ** 2)) / ww.sum(), "variance": np.sum(ww * (x - mean) ** 2) / ww.sum(),
            "below": w[M["mass"] < 2.95].sum() / w.sum(), "photon": np.sum(w * M["fsr"]) / w.sum(), "eff": ww.sum() ** 2 / np.sum(ww ** 2)}


class Step4:
    """Weight the model to the data in (softer muon pT, harder muon pT, |y|)."""

    def __init__(self, D, M):
        idx_d, self.nb = P2.index_nd(D, S3)
        self.tgt = np.clip(np.bincount(idx_d, weights=D["w"], minlength=self.nb), 0, None)
        self.idx_m, _ = P2.index_nd(M, S3)
        self.win = (M["mass"] >= 2.95) & (M["mass"] < 3.25)

    def __call__(self, w):
        mw = np.bincount(self.idx_m[self.win], weights=w[self.win], minlength=self.nb)
        r = np.divide(self.tgt, mw, out=np.zeros(self.nb), where=mw > 0)
        return w * r[self.idx_m], float(self.tgt[mw == 0].sum() / self.tgt.sum())


def paired(M, wa, wb, nsub=16):
    """Mean mass in the window with weights wa minus that with wb, on the same rows; error from nsub subsamples."""
    win = (M["mass"] >= 2.95) & (M["mass"] < 3.25)
    x, a, b = 1000.0 * M["mass"][win], wa[win], wb[win]
    sub = np.arange(x.size) % nsub
    f = lambda m: np.sum(a[m] * x[m]) / a[m].sum() - np.sum(b[m] * x[m]) / b[m].sum()
    d = np.array([f(sub == s) for s in range(nsub)])
    va = lambda w: np.sum(w * (x - np.sum(w * x) / w.sum()) ** 2) / w.sum()
    return f(np.ones(x.size, bool)), d.std(ddof=1) / np.sqrt(nsub), va(a) - va(b)


def show(name, r, truth=None, pair=None, lost=None):
    s = "  %-44s mean %9.4f +- %.4f  var %7.2f  below %.4f  eff %9.0f" % (name, r["mean"], r["emean"], r["variance"], r["below"], r["eff"])
    if truth is not None:
        s += "  | minus truth %+.4f +- %.4f" % (r["mean"] - truth["mean"], np.hypot(r["emean"], truth["emean"]))
    if pair is not None:
        s += "  | paired %+.4f +- %.4f (var %+.2f)" % pair
    if lost:
        s += "  lost %.4f" % lost
    print(s)
    out = {k: q(v, 9 if k == "mean" else 4) for k, v in r.items()}
    if truth is not None:
        out["minus_truth"] = [q(r["mean"] - truth["mean"], 3), q(np.hypot(r["emean"], truth["emean"]), 2)]
    if pair is not None:
        out["paired_to_reference"] = [q(pair[0], 3), q(pair[1], 2), q(pair[2], 3)]
    return out


def print_index(info, truth_fn=None):
    c = info["segment_centres_GeV"]
    print("   segment centres (GeV): " + " ".join("%6.1f" % x for x in c))
    for j, row in enumerate(info["local_index"]):
        print("   |y| bin %d  local index: " % j + " ".join("%6.2f" % x for x in row))
        print("              error      : " + " ".join("%6.2f" % x for x in info["local_index_error_from_data"][j]))
        if truth_fn is not None:
            ymid = 0.5 * (info["y_edges"][j] + info["y_edges"][j + 1])
            t = [truth_fn(x, ymid) for x in c]
            print("              truth at the bin's middle |y|: " + " ".join("%6.2f" % x for x in t))


def run_ka(folder):
    A, B = load_gun(folder, "A"), load_gun(folder, "B")
    bA, bB = base_weight(A["pt_pre"]), base_weight(B["pt_pre"])
    print("rows selected: A %d, B %d" % (A["mass"].size, B["mass"].size))
    res = {}
    for version in ("a", "b"):
        print("\n================ known answer, trigger version %s ================" % version)
        w_true_b = bB * np.exp(lns_true(B["pt_pre"], B["absy_pre"])) * trigger(B["mu_lo"], B["mu_hi"], version)
        winb = (B["mass"] >= 2.95) & (B["mass"] < 3.25)
        D = {k: x[winb] for k, x in B.items()}
        D["w"] = w_true_b[winb]
        truth = readings(B, w_true_b)
        out = {"truth_sample_B": show("truth (sample B, true spectrum x trigger)", truth)}
        print("  pseudo-data: share with softer muon < 8: %.3f, pair pT < 22: %.3f, pair pT < 24: %.3f" % (
            D["w"][D["mu_lo"] < 8].sum() / D["w"].sum(), D["w"][D["pt"] < 22].sum() / D["w"].sum(), D["w"][D["pt"] < 24].sum() / D["w"].sum()))
        step4 = Step4(D, A)
        s_true = bA * np.exp(lns_true(A["pt_pre"], A["absy_pre"]))
        out["K0_true_spectrum_true_trigger"] = show("K0 A: true spectrum x true trigger", readings(A, s_true * trigger(A["mu_lo"], A["mu_hi"], version)), truth)
        w_ref, lost = step4(s_true)
        out["K1_true_spectrum_step4"] = show("K1 A: true spectrum + step 4", readings(A, w_ref), truth, lost=lost)
        for name, fn in (("K2 A: rows as generated (index 3) + step 4", lns_power(3.0)), ("   A: pure power law 4.7 + step 4", lns_power(4.7))):
            w, lost = step4(bA * np.exp(fn(A["pt_pre"], A["absy_pre"])))
            out[name.strip()] = show(name, readings(A, w), truth, paired(A, w, w_ref), lost)
        fits = {}
        for (L, H) in ((8.5, 13.5), (9.0, 14.0), (10.0, 15.0)):
            for yname, ye in (("3y", Y3), ("1y", Y1)):
                spec, info = fit_spec(D, A, bA, L, H, ye)
                key = "fit_L%g_H%g_%s" % (L, H, yname)
                w, lost = step4(bA * np.exp(spec.lns(A["pt_pre"], A["absy_pre"])))
                print(" fit %s: %d iterations, left %.1e, plateau share of pseudo-data %.3f" % (key, info["iterations"], info["largest_log_ratio_left"], info["plateau_data"] / D["w"].sum()))
                if yname == "3y":
                    print_index(info, index_true)
                info["readings"] = show("   A: " + key + " + step 4", readings(A, w), truth, paired(A, w, w_ref), lost)
                fits[key] = info
                if (L, H, yname) == (9.0, 14.0, "3y"):
                    for tilt in (-2.0, -1.0, 1.0, 2.0):
                        wt, _ = step4(bA * np.exp(spec.with_tilt(tilt).lns(A["pt_pre"], A["absy_pre"])))
                        info["tilt_%+g" % tilt] = show("      tilt of the continuation %+g" % tilt, readings(A, wt), truth, paired(A, wt, w))
        out["fits"] = fits
        res["trigger_version_" + version] = out
    with open(os.path.join(HERE, "spectrum_fit_ka.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def run_data(folder):
    A, B = load_gun(folder, "A"), load_gun(folder, "B")
    M = {k: np.concatenate([A[k], B[k]]) for k in A}
    b = base_weight(M["pt_pre"], copies=2)
    D = P2.load_data()
    print("data signal %.0f, smallest pair pT %.2f; model rows %d" % (D["w"].sum(), D["pt"].min(), M["mass"].size))
    step4 = Step4(D, M)
    res, fits, specs = {}, {}, {}
    for (L, H) in ((8.5, 13.5), (9.0, 14.0), (10.0, 15.0), (11.0, 16.0)):
        for yname, ye in (("3y", Y3), ("1y", Y1)):
            spec, info = fit_spec(D, M, b, L, H, ye)
            key = "fit_L%g_H%g_%s" % (L, H, yname)
            specs[key], fits[key] = spec, info
            print(" fit %s: %d iterations, left %.1e, plateau share of the data %.3f" % (key, info["iterations"], info["largest_log_ratio_left"], info["plateau_data"] / D["w"].sum()))
            print_index(info)
    base = "fit_L9_H14_3y"
    w_ref, lost = step4(b * np.exp(specs[base].lns(M["pt_pre"], M["absy_pre"])))
    print("\n== readings (all selected rows, after step 4); paired = minus the reference %s ==" % base)
    res["reference"] = show("reference: " + base, readings(M, w_ref), lost=lost)
    for key, spec in specs.items():
        if key != base:
            w, lost = step4(b * np.exp(spec.lns(M["pt_pre"], M["absy_pre"])))
            fits[key]["readings"] = show(key, readings(M, w), pair=paired(M, w, w_ref), lost=lost)
    for tilt in (-2.0, -1.0, 1.0, 2.0):
        w, _ = step4(b * np.exp(specs[base].with_tilt(tilt).lns(M["pt_pre"], M["absy_pre"])))
        res["tilt_%+g" % tilt] = show("tilt of the continuation %+g" % tilt, readings(M, w), pair=paired(M, w, w_ref))
    for n in (3.0, 4.7, 6.7):
        w, _ = step4(b * np.exp(lns_power(n)(M["pt_pre"], M["absy_pre"])))
        res["pure_power_law_%g" % n] = show("pure power law %g" % n, readings(M, w), pair=paired(M, w, w_ref))
    # D5: the decay angle among plateau pairs, not used anywhere
    print("\n== decay angle among plateau pairs (9, 14), model over data, each normalised ==")
    ce = np.linspace(-0.8, 0.8, 17)
    selm = (M["mass"] >= 2.95) & (M["mass"] < 3.25) & (M["mu_lo"] >= 9) & (M["mu_hi"] >= 14)
    seld = (D["mu_lo"] >= 9) & (D["mu_hi"] >= 14)
    wm = b * np.exp(specs[base].lns(M["pt_pre"], M["absy_pre"]))
    cosres = {}
    for lo, hi in ((23.0, 30.0), (30.0, 40.0), (40.0, 110.0)):
        a = selm & (M["pt"] >= lo) & (M["pt"] < hi)
        d = seld & (D["pt"] >= lo) & (D["pt"] < hi)
        hm = np.histogram(M["cos"][a], bins=ce, weights=wm[a])[0]
        hd = np.histogram(D["cos"][d], bins=ce, weights=D["w"][d])[0]
        ed = np.sqrt(np.histogram(D["cos"][d], bins=ce, weights=D["w"][d] ** 2)[0])
        ratio = np.divide(hm / hm.sum(), hd / hd.sum(), out=np.zeros(16), where=hd > 0)
        err = np.divide(ed, hd, out=np.zeros(16), where=hd > 0)
        print("  pair pT %g-%g: " % (lo, hi) + " ".join("%5.2f" % x for x in ratio))
        print("     data error : " + " ".join("%5.2f" % x for x in err))
        cosres["%g_%g" % (lo, hi)] = {"cos_edges": [q(x, 3) for x in ce], "model_over_data": [q(x, 4) for x in ratio], "data_relative_error": [q(x, 2) for x in err]}
    res["fits"], res["decay_angle_among_plateau_pairs"] = fits, cosres
    with open(os.path.join(HERE, "spectrum_fit_data.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    {"ka": run_ka, "data": run_data}[sys.argv[1]](sys.argv[2])
