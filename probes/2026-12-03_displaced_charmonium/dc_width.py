# -*- coding: utf-8 -*-
"""Is the width difference between the two charge orderings the track fit's own correlation?  (probe; CPU; data only)

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  No model and no fit of the response enter here.
Added after dc_origin.py and the rerun of step two: this script was written knowing that the J/psi peak is wider when
D = phi(mu-) - phi(mu+) is positive (variance ratio about 1.10 in a +-60 MeV window, dc_origin.json) and that step
two's J/psi group variance rows fail by about +3% / -6% in the two orderings in every window (nd_vtx_run.json).
The SIGN of the difference is therefore not a prediction of this script.  Its size against the pair's geometry is.

What is being explained.  After each muon's phi is moved to the decay point the J/psi's MEAN mass no longer depends
on the charge ordering, but its WIDTH does.  A response that acts on each muon's curvature alone cannot make the width
depend on the ordering.

Hypothesis.  The track fit measures a muon's direction well at some radius r_p inside the tracker and its curvature
along the whole track.  The stored direction is the one extrapolated back to the beam line; with the convention the
displaced-decay correction has verified on data (B along +z: phi(path s) = phi(stored) - q KB s / pT),
    phi(stored) = phi(at r_p) + q KB r_p / pT ,        KB = 0.011392 GeV/cm  (3.8 T)
so an error of the momentum rotates the stored direction:  d(phi) = q KB r_p d(1/pT).
For a pair, with delta_i the relative momentum error of muon i (massless approximation, first order):
    d(ln m) = delta_1 (1/2 + KB r_p pT_2 sin D / m^2) + delta_2 (1/2 + KB r_p pT_1 sin D / m^2)
For D > 0 (the muons bend away from each other) the two sources add; for D < 0 they partly cancel.  With equal
relative resolutions and equal pT of the two muons
    variance(D > 0) / variance(D < 0) = ((1 + x) / (1 - x))^2 ,    x = KB r_p |w| ,    w = (pT_1 + pT_2) sin D / m0^2 .
|w| is the share of the opening angle that lies in phi, times about 2 / m0: it runs from 0 (the pair opens in eta
only) to about 0.65 / GeV for the J/psi, 0.21 for the Upsilon(1S), 0.02 for the Z.  One number, r_p, fixes all of
them.  A natural value is the radius at which the pixel barrel pins the direction: its layers sit at 4.4, 7.3 and
10.2 cm.

The test.  Pairs: exactly two muons, opposite sign, pT > 3.5, |eta| < 2.4 (extraction); softer muon >= 8 and harder
>= 13 GeV; both |eta| < 1.2; the pair has a decay point; each phi moved to it (dc_origin.decay_point).  w is computed
with m0 (not the pair's own mass, so the classes do not select on the mass).
Statistic: the half-width sigma68 of the central 68.27% of the mass distribution in m0 +- W after subtracting a
straight line through two side bands; R = (sigma68(D > 0) / sigma68(D < 0))^2.  Why not the variance in the window:
a truncated variance compresses a width ratio (by about a half at +-2 sigma) and a wide window is dominated by the
tails; sigma68 is the project's own measure of the core width and needs no line-shape model.
Errors: delete-one jackknife over 20 groups of events (the event's index in its file mod 20).
J/psi: W = 0.10 GeV, bins of 0.5 MeV, side bands [m0 -+ 0.26, m0 -+ 0.17) (the project's); two classes of the outermost
|eta| (0-0.6, 0.6-1.2) times five classes of |w| with equal numbers of pairs: ten points.
Fits to the ten points: (i) straight line R = c0 + c1 |w| (two parameters; c0 = 1 expected);
(ii) R = ((1 + KB r_p |w|) / (1 - KB r_p |w|))^2 (one parameter).
Upsilon(1S), a cross-check with nothing fitted to it: W = 0.20 GeV, bins of 1 MeV, low band [m0 - 0.50, m0 - 0.30),
high band [10.70, 11.10) (above the Upsilon(3S)); one |eta| class, two halves of |w|.  Its background under the peak
is several times the J/psi's, so the same two points are also computed with a near high band [m0 + 0.26, m0 + 0.34)
(between the 1S and the 2S, not clean); the spread between the two choices is reported.

Known answers (written before any run; toys built on the data's own kinematics, no background):
  each selected J/psi pair in m0 +- 0.10 gets  pT_i' = pT_i (1 + delta_i),  delta_i ~ N(0, 0.012),
  phi_i' = phi_i + q_i KB r_p (1 / pT_i' - 1 / pT_i),  and the mass  m0 x mass(pT', eta, phi') / mass(pT, eta, phi).
  KW1  injected r_p = 7 cm: fit (ii) returns r_p within 2 of its errors of 7 and within 10% of 7.
  KW2  injected r_p = 0: fit (ii) returns |r_p| below 2 of its errors and below 0.7 cm.
Written before the run on data (2026-12-03; probability):
  PW1 (0.70)  J/psi, fit (i): the intercept c0 is within 0.03 of 1 (no width difference for pairs opening in eta).
  PW2 (0.65)  J/psi, fit (ii): r_p lies between 4 and 11 cm and is more than 5 of its errors from zero.
  PW3 (0.55)  J/psi, fit (ii): chi2 over the ten points below the 99.7% point of chi2 with 9 degrees of freedom (24.97).
  PW4 (0.55)  Upsilon(1S): both measured R (far high band) lie within 2 of their errors of the value predicted from
              the J/psi's r_p and the Upsilon's own mean |w|.
  PW5 (0.60)  J/psi: the two |eta| classes fitted separately give r_p within 2.5 combined errors of each other.
usage: python -B dc_width.py -> dc_width.json

Added after the first full run (post hoc; the expectation is written here before the control was run).
  DC_WIDTH_PHI=stored repeats everything with the directions AS STORED (same pairs: those with a decay point) and
  writes dc_width_stored.json.  Why: the move to the decay point uses the two impact parameters, and a curvature
  error shifts a track's position at the beam line as well as its direction (by about KB r_p^2 d(1/pT) / 2), so the
  measured decay point, and with it the move, follows the same curvature error.  First-order size of this feedback
  relative to the effect itself: KB r_p / (pT sin D), about 6% for pairs opening in phi and more for pairs opening in
  eta.  dc_origin.json's pooled variance ratio grew from 1.082 to 1.101 with the move, which suggests more.
  Expectation (0.6): with the stored directions r_p comes out lower than with the moved ones by 5% to 25%.
  The stored value is the one that applies to data used as stored (the Upsilon and the Z in this project).
"""
import json
import math
import os
import sys
import time

import numpy as np
from scipy.stats import chi2 as chi2_dist

from dc_common import mass
import dc_origin as O

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
KB = O.KB
STORED = os.environ.get("DC_WIDTH_PHI", "moved") == "stored"       # the control added after the first run: directions as stored
SUFFIX = "_stored" if STORED else ""
NG = 20                                             # jackknife groups
Q = (0.158655, 0.841345)                            # the central 68.27%
M0_J, M0_U = 3.0969, 9.4603
wrap = lambda f: (f + math.pi) % (2.0 * math.pi) - math.pi


def pairs(raw, lo, hi):
    """The selected pairs of one mass range, phi moved to the decay point."""
    pre = (raw["m"] >= lo - 0.05) & (raw["m"] < hi + 0.05)
    g = lambda k: raw[k][pre].astype(np.float64)
    pt1, pt2, e1, e2, f1, f2, q1 = g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
    v = O.decay_point(pt1, f1, pt2, f2, q1, g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2"))
    a1, a2 = (f1, f2) if STORED else (v["f1v"], v["f2v"])
    m = mass(pt1, e1, a1, pt2, e2, a2)
    keep = v["ok"] & (np.abs(e1) < 1.2) & (np.abs(e2) < 1.2) & (m >= lo) & (m < hi) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
    k = lambda a: a[keep]
    return dict(m=k(m), pt1=k(pt1), pt2=k(pt2), e1=k(e1), e2=k(e2), f1=k(a1), f2=k(a2), q1=k(q1), grp=(raw["entry"][pre][keep] % NG).astype(np.int64))


def geometry(P, m0):
    """Signed w of each pair [1/GeV] and the outermost |eta|."""
    pos1 = P["q1"] > 0
    D = wrap(np.where(pos1, P["f2"], P["f1"]) - np.where(pos1, P["f1"], P["f2"]))          # phi(mu-) - phi(mu+)
    return (P["pt1"] + P["pt2"]) * np.sin(D) / m0 ** 2, np.maximum(np.abs(P["e1"]), np.abs(P["e2"]))


def s68(h, nb, lo, bw, bands):
    """Half-width of the central 68.27% of the histogram h (bin width bw, first edge lo, relative to m0) after
    subtracting a straight line through the two side bands (counts nb; None: no background)."""
    x = lo + bw * (np.arange(h.size) + 0.5)
    sig = h.astype(np.float64)
    if bands is not None:
        (a0, a1), (b0, b1) = bands
        dl, dh = nb[0] / (a1 - a0), nb[1] / (b1 - b0)
        xl, xh = 0.5 * (a0 + a1), 0.5 * (b0 + b1)
        slope = (dh - dl) / (xh - xl)
        sig = sig - (dl + slope * (x - xl)) * bw
    c = np.concatenate([[0.0], np.cumsum(sig)])
    q = []
    for p in Q:
        t = p * c[-1]
        i = int(np.argmax(c >= t))
        q.append(lo + bw * (i - 1 + (t - c[i - 1]) / (c[i] - c[i - 1])))
    return 0.5 * (q[1] - q[0]), float(c[-1])


def measure(m, w, outer, grp, m0, W, bw, bands, eta_edges, nw):
    """R = (sigma68(D > 0) / sigma68(D < 0))^2 per (class of the outermost |eta|, class of |w|), with jackknife errors."""
    x = m - m0
    inwin = (x >= -W) & (x < W)
    nbin = int(round(2 * W / bw))
    ib = np.clip(((x + W) / bw).astype(np.int64), 0, nbin - 1)
    aw = np.abs(w)
    out = []
    for ie in range(len(eta_edges) - 1):
        se = (outer >= eta_edges[ie]) & (outer < eta_edges[ie + 1])
        edges = np.quantile(aw[se & inwin], np.linspace(0.0, 1.0, nw + 1))
        edges[0], edges[-1] = 0.0, np.inf
        for iw in range(nw):
            sw = se & (aw >= edges[iw]) & (aw < edges[iw + 1])
            H, B = np.zeros((2, NG, nbin)), np.zeros((2, NG, 2))
            for o, so in enumerate((sw & (w < 0), sw & (w > 0))):
                s = so & inwin
                H[o] = np.bincount(grp[s] * nbin + ib[s], minlength=NG * nbin).reshape(NG, nbin)
                if bands is not None:
                    for b, (b0, b1) in enumerate(bands):
                        t = so & (x >= b0) & (x < b1)
                        B[o, :, b] = np.bincount(grp[t], minlength=NG)

            def ratio(Hs, Bs):
                a, na = s68(Hs[1], Bs[1], -W, bw, bands)
                b, nb_ = s68(Hs[0], Bs[0], -W, bw, bands)
                return (a / b) ** 2, a, b, na, nb_

            R, sp, sn, n_p, n_n = ratio(H.sum(axis=1), B.sum(axis=1))
            jk = np.array([ratio(H.sum(axis=1) - H[:, g], B.sum(axis=1) - B[:, g])[0] for g in range(NG)])
            err = math.sqrt((NG - 1) / NG * np.sum((jk - jk.mean()) ** 2))
            out.append({"outer_abs_eta": [float(eta_edges[ie]), float(eta_edges[ie + 1])], "w_class": iw, "mean_abs_w": float(aw[sw & inwin].mean()),
                        "R": float(R), "R_error": float(err), "sigma68_positive_MeV": 1e3 * sp, "sigma68_negative_MeV": 1e3 * sn,
                        "signal_positive": n_p, "signal_negative": n_n,
                        "background_share_positive": float(1.0 - n_p / max(H[1].sum(), 1.0)), "background_share_negative": float(1.0 - n_n / max(H[0].sum(), 1.0))})
    return out


def shape(rp, w):
    x = KB * rp * w
    return ((1.0 + x) / (1.0 - x)) ** 2


def fits(pts):
    """Fit (i): straight line; fit (ii): the one-parameter form.  Errors of (ii) from the chi2 + 1 interval of a scan."""
    w, R, e = (np.array([p[k] for p in pts]) for k in ("mean_abs_w", "R", "R_error"))
    A = np.stack([np.ones_like(w), w], axis=1) / e[:, None]
    cov = np.linalg.inv(A.T @ A)
    c = cov @ (A.T @ (R / e))
    chi_line = float(np.sum(((R - c[0] - c[1] * w) / e) ** 2))
    grid = np.arange(-15.0, 40.0, 0.002)
    chi = np.array([np.sum(((R - shape(r, w)) / e) ** 2) for r in grid])
    i = int(np.argmin(chi))
    inside = grid[chi <= chi[i] + 1.0]
    return {"line": {"c0": float(c[0]), "c0_error": float(math.sqrt(cov[0, 0])), "c1": float(c[1]), "c1_error": float(math.sqrt(cov[1, 1])), "chi2": chi_line, "ndf": len(pts) - 2},
            "one_parameter": {"r_p_cm": float(grid[i]), "r_p_error_cm": float(0.5 * (inside[-1] - inside[0])), "chi2": float(chi[i]), "ndf": len(pts) - 1,
                              "p_value": float(chi2_dist.sf(chi[i], len(pts) - 1)), "chi2_at_r_p_0": float(np.sum(((R - 1.0) / e) ** 2))}}


def toy(P, m0, rp, seed):
    """The known-answer toy: the data's own kinematics, a Gaussian momentum error per muon, the direction rotated with it."""
    rng = np.random.default_rng(seed)
    d1, d2 = rng.normal(0.0, 0.012, P["m"].size), rng.normal(0.0, 0.012, P["m"].size)
    p1, p2 = P["pt1"] * (1.0 + d1), P["pt2"] * (1.0 + d2)
    f1 = wrap(P["f1"] + P["q1"] * KB * rp * (1.0 / p1 - 1.0 / P["pt1"]))
    f2 = wrap(P["f2"] - P["q1"] * KB * rp * (1.0 / p2 - 1.0 / P["pt2"]))
    T = dict(P, pt1=p1, pt2=p2, f1=f1, f2=f2)
    T["m"] = m0 * mass(p1, P["e1"], f1, p2, P["e2"], f2) / mass(P["pt1"], P["e1"], P["f1"], P["pt2"], P["e2"], P["f2"])
    return T


def show(log, name, pts):
    for p in pts:
        log("  %-12s |eta| %.1f-%.1f  |w| class %d  mean |w| %.3f  R %.4f +- %.4f  sigma68 %.2f / %.2f MeV  signal %.0f / %.0f  background share %.3f / %.3f"
            % (name, p["outer_abs_eta"][0], p["outer_abs_eta"][1], p["w_class"], p["mean_abs_w"], p["R"], p["R_error"], p["sigma68_positive_MeV"], p["sigma68_negative_MeV"],
               p["signal_positive"], p["signal_negative"], p["background_share_positive"], p["background_share_negative"]))


def main():
    t0 = time.time()
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    out = {"label": "probe, sandbox; data readings are not results", "KB_GeV_per_cm": KB, "directions": "as stored" if STORED else "moved to the decay point"}
    bands_j = ((-0.26, -0.17), (0.17, 0.26))
    PJ = pairs(O.load("charm"), M0_J - 0.27, M0_J + 0.27)
    wj, oj = geometry(PJ, M0_J)
    log("J/psi: %d selected pairs in m0 +- 0.27 GeV, %d in m0 +- 0.10   (%.0f s)" % (PJ["m"].size, int((np.abs(PJ["m"] - M0_J) < 0.10).sum()), time.time() - t0))

    # ---- known answers: toys on the data's own kinematics
    core = np.abs(PJ["m"] - M0_J) < 0.10
    PC = {k: v[core] for k, v in PJ.items()}
    out["known_answers"] = {}
    for key, rp, seed in (("KW1", 7.0, 20261203), ("KW2", 0.0, 20261204)):
        T = toy(PC, M0_J, rp, seed)
        wt, ot = geometry(T, M0_J)
        pts = measure(T["m"], wt, ot, T["grp"], M0_J, 0.10, 0.0005, None, (0.0, 0.6, 1.2), 5)
        f = fits(pts)
        r, e = f["one_parameter"]["r_p_cm"], f["one_parameter"]["r_p_error_cm"]
        ok = (abs(r - 7.0) < 2 * e and abs(r - 7.0) < 0.7) if rp > 0 else (abs(r) < 2 * e and abs(r) < 0.7)
        out["known_answers"][key] = {"injected_r_p_cm": rp, "points": pts, "fits": f, "pass": bool(ok)}
        log("%s  toy with r_p = %.1f cm: fit (ii) r_p = %.3f +- %.3f cm, chi2 %.1f / %d ; line c0 %.4f +- %.4f, c1 %.4f +- %.4f  -> %s"
            % (key, rp, r, e, f["one_parameter"]["chi2"], f["one_parameter"]["ndf"], f["line"]["c0"], f["line"]["c0_error"], f["line"]["c1"], f["line"]["c1_error"], ok))
        show(log, key, pts)
    if not all(v["pass"] for v in out["known_answers"].values()):
        log("a known answer is not met: the data are not read")
        json.dump(out, open(os.path.join(HERE, "dc_width%s.json" % SUFFIX), "w", encoding="utf-8"), indent=1)
        open(os.path.join(HERE, "log_width%s.txt" % SUFFIX), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        return

    # ---- data: the J/psi
    pts = measure(PJ["m"], wj, oj, PJ["grp"], M0_J, 0.10, 0.0005, bands_j, (0.0, 0.6, 1.2), 5)
    show(log, "J/psi", pts)
    f = fits(pts)
    per_eta = [fits([p for p in pts if p["outer_abs_eta"][0] == lo]) for lo in (0.0, 0.6)]
    out["J/psi"] = {"points": pts, "fits": f, "fits_per_eta_class": per_eta}
    one, line = f["one_parameter"], f["line"]
    log("J/psi fit (i): c0 %.4f +- %.4f, c1 %.4f +- %.4f per (1/GeV), chi2 %.1f / %d" % (line["c0"], line["c0_error"], line["c1"], line["c1_error"], line["chi2"], line["ndf"]))
    log("J/psi fit (ii): r_p = %.3f +- %.3f cm, chi2 %.1f / %d (p %.3g) ; chi2 at r_p = 0: %.1f" % (one["r_p_cm"], one["r_p_error_cm"], one["chi2"], one["ndf"], one["p_value"], one["chi2_at_r_p_0"]))
    for lo, fe in zip((0.0, 0.6), per_eta):
        log("   outermost |eta| %.1f-%.1f: r_p = %.3f +- %.3f cm, chi2 %.1f / %d" % (lo, lo + 0.6, fe["one_parameter"]["r_p_cm"], fe["one_parameter"]["r_p_error_cm"], fe["one_parameter"]["chi2"], fe["one_parameter"]["ndf"]))
    del PJ, PC

    # ---- data: the Upsilon(1S), nothing fitted to it
    PU = pairs(O.load("upsilon"), M0_U - 0.52, 11.12)
    wu, ou = geometry(PU, M0_U)
    far = ((-0.50, -0.30), (10.70 - M0_U, 11.10 - M0_U))
    near = ((-0.50, -0.30), (0.26, 0.34))
    U = {}
    for name, bands in (("far_high_band", far), ("near_high_band", near)):
        up = measure(PU["m"], wu, ou, PU["grp"], M0_U, 0.20, 0.001, bands, (0.0, 1.2), 2)
        for p in up:
            p["R_predicted_from_the_Jpsi"] = float(shape(one["r_p_cm"], p["mean_abs_w"]))
            p["R_predicted_error"] = float(abs(shape(one["r_p_cm"] + one["r_p_error_cm"], p["mean_abs_w"]) - p["R_predicted_from_the_Jpsi"]))
            p["difference_in_errors"] = float((p["R"] - p["R_predicted_from_the_Jpsi"]) / math.hypot(p["R_error"], p["R_predicted_error"]))
        show(log, "Upsilon " + name[:4], up)
        for p in up:
            log("     predicted from the J/psi's r_p: %.4f +- %.4f ; measured - predicted = %+.2f errors" % (p["R_predicted_from_the_Jpsi"], p["R_predicted_error"], p["difference_in_errors"]))
        U[name] = {"points": up, "fits": fits(up)}
        log("   Upsilon alone (%s), fit (ii): r_p = %.2f +- %.2f cm" % (name, U[name]["fits"]["one_parameter"]["r_p_cm"], U[name]["fits"]["one_parameter"]["r_p_error_cm"]))
    out["Upsilon(1S)"] = U

    # ---- the predictions
    d = per_eta[0]["one_parameter"]["r_p_cm"] - per_eta[1]["one_parameter"]["r_p_cm"]
    de = math.hypot(per_eta[0]["one_parameter"]["r_p_error_cm"], per_eta[1]["one_parameter"]["r_p_error_cm"])
    T = {"PW1": {"c0": line["c0"], "c0_error": line["c0_error"], "hit": bool(abs(line["c0"] - 1.0) < 0.03)},
         "PW2": {"r_p_cm": one["r_p_cm"], "r_p_error_cm": one["r_p_error_cm"], "hit": bool(4.0 <= one["r_p_cm"] <= 11.0 and one["r_p_cm"] > 5 * one["r_p_error_cm"])},
         "PW3": {"chi2": one["chi2"], "line": float(chi2_dist.ppf(0.997, one["ndf"])), "hit": bool(one["chi2"] < chi2_dist.ppf(0.997, one["ndf"]))},
         "PW4": {"differences_in_errors": [p["difference_in_errors"] for p in U["far_high_band"]["points"]], "hit": bool(all(abs(p["difference_in_errors"]) < 2.0 for p in U["far_high_band"]["points"]))},
         "PW5": {"difference_cm": d, "combined_error_cm": de, "hit": bool(abs(d) < 2.5 * de)}}
    out["tests"] = T
    log("predictions: " + json.dumps(T))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "dc_width%s.json" % SUFFIX), "w", encoding="utf-8"), indent=1)
    open(os.path.join(HERE, "log_width%s.txt" % SUFFIX), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
