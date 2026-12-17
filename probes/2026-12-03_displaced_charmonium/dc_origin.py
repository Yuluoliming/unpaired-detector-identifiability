# -*- coding: utf-8 -*-
"""Is the charge-ordering split of the charmonium mass made by displaced decays?  A direct test (probe; CPU; data only).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  No model and no fit enter here.

What is being explained.  In data the J/psi mass is 5.66 +- 0.07 MeV lower when the negative muon sits at the larger
phi than when it sits at the smaller phi (both muons |eta| < 1.2, window 2.95-3.25 GeV); the psi(2S) shows the same,
the Upsilon(1S) and the Z do not (probes/2026-12-03_network_step2_data/nd_ordering.py).  These are the rows on which
step two of the network route does not close.

Mechanism under test.  A charmonium from a b hadron decays millimetres away from the beam line.  The stored direction
of a muon is its direction at the closest approach to the beam line, a transverse path s before the decay point.  In
a field B along +z a charge q turns by  d(phi)/d(path) = -q KB / pT,  KB = 0.299792458 x 3.8 T = 1.1392 GeV/m
= 0.011392 GeV/cm  (Lorentz force; 3.8 T is the nominal field of the CMS solenoid), so
    phi(at the decay point) = phi(stored) - q KB s / pT .
The two muons turn in opposite senses, so the opening angle in phi, and with it the mass, is under-estimated for one
charge ordering and over-estimated for the other.  With B along +z the mass comes out too LOW when the negative muon
is at the larger phi: the sign seen.

The test, with nothing adjustable.  The decay point V in the transverse plane follows from the two impact parameters
(over these millimetres each track is a straight line:  -Vx sin(phi_i) + Vy cos(phi_i) = dxy_i,  the convention
dxy = (-vx py + vy px) / pT with the reference point taken relative to the primary vertex):
    Vx = (d1 cos(phi2) - d2 cos(phi1)) / sin(phi2 - phi1),    Vy = (d1 sin(phi2) - d2 sin(phi1)) / sin(phi2 - phi1)
    L        = V . (unit vector of the pair's pT)                  decay length along the flight
    sigma_L  from dxyErr1 and dxyErr2 by propagation (the primary vertex's own error is left out)
    s_i      = V . (unit vector of muon i)                         path from the closest approach to the decay point
    phi_i'   = phi_i - q_i KB s_i / pT_i ,      m' = mass(pT, eta, phi')
Pairs with a missing impact parameter (-999 in the file: the muon has no global track; also |dxy| >= 50 cm or an error
outside (0, 10) cm) or with |sin(phi2 - phi1)| < 1e-3 have no decay point here and keep their mass.
If the mechanism is right: pairs with L compatible with zero show no split; pairs with a long L show a large one;
after the correction the split is gone, at every L; the Upsilon(1S) and the Z do not move.

Selection, windows, regions and the statistic are those of nd_ordering.py: exactly two muons, opposite sign,
pT > 3.5 GeV, |eta| < 2.4; for the three onia softer muon >= 8 GeV and harder >= 13 GeV;
D_phi = phi(mu-) - phi(mu+) from the STORED directions, wrapped to (-pi, pi];
S = mean mass (D_phi > 0) - mean mass (D_phi < 0), hard window edges, error from the two sample variances.
"After" means: the same statistic on m', the window applied to m'.

Written before any run of this script, the smoke included (2026-12-03; probability):
  KO1 (known answer)  Without the impact parameters this extraction reproduces nd_ordering.json for the four
       resonances (barrel, wide window): pair counts of both orderings within 5, S within 0.002 MeV.
  KO2 (known answer; fixes a convention)  b hadrons fly along their momentum, so L must have its long tail on the
       positive side: among the J/psi barrel pairs of the wide window  count(L/sigma_L > 5) >= 5 x count(L/sigma_L < -5).
       If the ratio is below 1/5 the stored dxy has the opposite sign convention: it is flipped and the fact recorded.
       In between: stop.  The charge ordering does not enter this choice.
  KO3 (known answer)  The Upsilon(1S) is prompt: the core of L/sigma_L of its barrel pairs (half the central 68.27%
       interval) lies between 0.8 and 1.5 (sigma_L leaves out the primary vertex's error, so a little above 1).
  PA1 (0.75)  J/psi, barrel, wide: pairs with |L/sigma_L| < 2 have |S| < 1.0 MeV (all pairs: -5.66).
  PA2 (0.70)  J/psi, barrel, wide: pairs with L/sigma_L >= 5 have S < -10 MeV.
  PA3 (0.60)  J/psi, barrel, wide, pairs with a decay point, after the correction: |S| < 0.8 MeV.
  PA4 (0.60)  psi(2S), barrel, wide, pairs with a decay point, after: |S| < 1.0 MeV (all pairs before: -3.19 +- 0.32).
  PA5 (0.60)  J/psi, barrel, wide, five bins of L from 0.02 to 1 cm: |S| after is below a quarter of |S| before in at
              least four of the five bins.
  PA6 (0.80)  Upsilon(1S) (barrel) and Z (all eta), wide: the correction moves S by less than one of its errors.
  PA7 (0.55)  J/psi, barrel, m0 +- 60 MeV, both orderings together: the variance after is lower than before by 1% to 6%.
  PA8 (0.50)  J/psi, outermost muon at |eta| >= 1.8, wide, both orderings together: the mean mass after is higher than
              before by 0.3 to 3 MeV (outside the barrel the ordering with mu- at the larger phi is the commoner, 3 to 2).
usage: python -B dc_origin.py -> dc_origin.json        (DC_SMOKE=1: the smoke product of dc_extract.py; KO1 skipped)
"""
import glob
import json
import math
import os
import sys

import numpy as np

from dc_common import mass

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.environ.get("DC_SMOKE", "") == "1"
DATA = "D:/otus_program_data/dimuon_dxy_v1" + ("_smoke" if SMOKE else "")
REF = os.path.join(os.path.dirname(HERE), "2026-12-03_network_step2_data", "nd_ordering.json")
KB = 0.299792458e-2 * 3.8                           # GeV / cm
RES = {"J/psi": dict(file="charm", m0=3.0969, wide=(2.95, 3.25), narrow=0.06, read=(2.80, 3.40), steps=True),
       "psi(2S)": dict(file="charm", m0=3.6861, wide=(3.5661, 3.8061), narrow=0.06, read=(3.44, 3.93), steps=True),
       "Upsilon(1S)": dict(file="upsilon", m0=9.4603, wide=(9.2103, 9.7103), narrow=0.12, read=(8.90, 9.86), steps=True),
       "Z": dict(file="z", m0=91.1876, wide=(81.0, 101.0), narrow=5.0, read=(81.0, 101.0), steps=False)}
CLASSES = (("prompt_like", lambda x: np.abs(x) < 2.0), ("between", lambda x: (x >= 2.0) & (x < 5.0)), ("displaced", lambda x: x >= 5.0), ("negative", lambda x: x <= -2.0))
LBINS = (0.02, 0.05, 0.10, 0.20, 0.40, 1.00)
ETAB = (0.0, 0.6, 1.2, 1.8, 2.4)
NH = 60


def load(rng):
    parts = [np.load(p) for p in sorted(glob.glob(os.path.join(DATA, rng + "_*.npz")))]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2, sgn=1.0):
    """The decay point of a pair from the two impact parameters, and the muons' phi moved to it.
    Inputs: float64 arrays; r = stored dxy (cm), s = its error (cm); q1 = charge of muon 1 (muon 2 has the opposite).
    Returns ok (the pair has a decay point), L and sigma_L (cm; NaN where not ok), phi1' and phi2' (wrapped to (-pi, pi];
    the stored phi where not ok)."""
    px, py = pt1 * np.cos(f1) + pt2 * np.cos(f2), pt1 * np.sin(f1) + pt2 * np.sin(f2)
    ptp = np.hypot(px, py)
    det = np.sin(f2 - f1)
    valid = (np.abs(r1) < 50.0) & (np.abs(r2) < 50.0) & (s1 > 0.0) & (s1 < 10.0) & (s2 > 0.0) & (s2 < 10.0)
    ok = valid & (np.abs(det) > 1e-3) & (ptp > 0.0)
    dt = np.where(ok, det, 1.0)
    d1, d2 = np.where(ok, sgn * r1, 0.0), np.where(ok, sgn * r2, 0.0)
    vx = (d1 * np.cos(f2) - d2 * np.cos(f1)) / dt
    vy = (d1 * np.sin(f2) - d2 * np.sin(f1)) / dt
    pp = np.where(ptp > 0.0, ptp, 1.0)
    ux, uy = px / pp, py / pp
    L = vx * ux + vy * uy
    c1 = (np.cos(f2) * ux + np.sin(f2) * uy) / dt
    c2 = -(np.cos(f1) * ux + np.sin(f1) * uy) / dt
    sig = np.sqrt((c1 * np.where(ok, s1, 1.0)) ** 2 + (c2 * np.where(ok, s2, 1.0)) ** 2)
    p1 = vx * np.cos(f1) + vy * np.sin(f1)                     # transverse path of muon 1 from its closest approach to the decay point, cm
    p2 = vx * np.cos(f2) + vy * np.sin(f2)
    wrap = lambda f: (f + math.pi) % (2.0 * math.pi) - math.pi
    f1v = np.where(ok, wrap(f1 - q1 * KB * p1 / pt1), f1)
    f2v = np.where(ok, wrap(f2 + q1 * KB * p2 / pt2), f2)      # the second muon carries the opposite charge
    return dict(ok=ok, valid=valid, ptp=ptp, L=np.where(ok, L, np.nan), sig=np.where(ok, sig, np.nan), f1v=f1v, f2v=f2v)


def derive(raw, cfg, sgn):
    """The pairs of one resonance: stored mass m, corrected mass mc, signed opening angle, decay length and its significance."""
    m = raw["m"]
    keep = (m >= cfg["read"][0]) & (m < cfg["read"][1])
    if cfg["steps"]:
        keep &= (np.minimum(raw["pt1"], raw["pt2"]) >= 8.0) & (np.maximum(raw["pt1"], raw["pt2"]) >= 13.0)
    g = lambda k: raw[k][keep].astype(np.float64)
    m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
    pos1 = q1 > 0
    fp, fn = np.where(pos1, f1, f2), np.where(pos1, f2, f1)
    dphi = (fn - fp + math.pi) % (2.0 * math.pi) - math.pi
    v = decay_point(pt1, f1, pt2, f2, q1, g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2"), sgn)
    ok = v["ok"]
    with np.errstate(invalid="ignore"):
        x = np.where(ok, v["L"] / np.where(ok & (v["sig"] > 0.0), v["sig"], 1.0), np.nan)
    mc = np.where(ok, mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
    return dict(m=m, mc=mc, dphi=dphi, barrel=(np.abs(e1) < 1.2) & (np.abs(e2) < 1.2), outer=np.maximum(np.abs(e1), np.abs(e2)), ptp=v["ptp"], ok=ok, valid=v["valid"],
                L=v["L"], x=x, sig=v["sig"])


def split(m, dphi, lo, hi):
    w = (m >= lo) & (m < hi)
    a, b = m[w & (dphi > 0)], m[w & (dphi < 0)]
    if a.size < 50 or b.size < 50:
        return None
    S = a.mean() - b.mean()
    err = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    vr = a.var(ddof=1) / b.var(ddof=1)                         # added after the first full run: the two orderings' widths
    return {"pairs_positive": int(a.size), "pairs_negative": int(b.size), "S_MeV": 1e3 * S, "error_MeV": 1e3 * err, "S_in_errors": S / err,
            "mean_positive_GeV": float(a.mean()), "mean_negative_GeV": float(b.mean()),
            "variance_ratio_positive_over_negative": float(vr), "variance_ratio_error": float(vr * math.sqrt(2.0 / (a.size - 1) + 2.0 / (b.size - 1)))}


def both(d, sel, lo, hi):
    return {"before": split(d["m"][sel], d["dphi"][sel], lo, hi), "after": split(d["mc"][sel], d["dphi"][sel], lo, hi)}


def moments(m, lo, hi):
    w = (m >= lo) & (m < hi)
    if w.sum() < 50:
        return None
    return {"pairs": int(w.sum()), "mean_GeV": float(m[w].mean()), "variance_GeV2": float(m[w].var(ddof=1))}


def fmt(s):
    return "%+8.3f +- %.3f MeV (%d / %d)" % (s["S_MeV"], s["error_MeV"], s["pairs_positive"], s["pairs_negative"]) if s else "too few pairs"


def main():
    log = lambda s: print(s, flush=True)
    out = {"label": "probe, sandbox; no model, no fit", "smoke": SMOKE, "KB_GeV_per_cm": KB}
    raw = {r: load(r) for r in ("charm", "upsilon", "z")}
    # ---- KO2: the sign convention of the stored dxy, from the side of the long tail of the decay length
    sgn = 1.0
    d = derive(raw["charm"], RES["J/psi"], sgn)
    lo, hi = RES["J/psi"]["wide"]
    w = d["barrel"] & d["ok"] & (d["m"] >= lo) & (d["m"] < hi)
    npos, nneg = int(np.sum(d["x"][w] > 5.0)), int(np.sum(d["x"][w] < -5.0))
    ratio = npos / max(nneg, 1)
    out["KO2"] = {"pairs_L_over_sigma_above_5": npos, "pairs_L_over_sigma_below_minus_5": nneg, "ratio": ratio}
    if ratio >= 5.0:
        out["KO2"].update({"dxy_sign_kept": True, "pass": True})
    elif ratio <= 0.2:
        sgn = -1.0
        out["KO2"].update({"dxy_sign_kept": False, "pass": True})
    else:
        out["KO2"].update({"pass": False})
        log("KO2: tail ratio %.2f, neither side dominates -> stop" % ratio)
        json.dump(out, open(os.path.join(HERE, "dc_origin%s.json" % ("_smoke" if SMOKE else "")), "w", encoding="utf-8"), indent=1)
        return
    log("KO2: pairs with L/sigma_L > 5: %d ; below -5: %d ; ratio %.1f -> dxy sign %s" % (npos, nneg, ratio, "kept" if sgn > 0 else "FLIPPED"))
    out["dxy_sign"] = sgn
    D = {name: derive(raw[cfg["file"]], cfg, sgn) for name, cfg in RES.items()}
    ref = None if SMOKE else json.load(open(REF, encoding="utf-8"))
    ko1 = {}
    for name, cfg in RES.items():
        d = D[name]
        m0, (lo, hi), nw = cfg["m0"], cfg["wide"], cfg["narrow"]
        inw = (d["m"] >= lo) & (d["m"] < hi)
        r = {"pairs_read": int(d["m"].size), "share_with_both_impact_parameters": float(d["valid"].mean()), "share_with_a_decay_point": float(d["ok"].mean()),
             "share_with_a_decay_point_wide_barrel": float(d["ok"][inw & d["barrel"]].mean())}
        for region, sel in (("barrel", d["barrel"]), ("all_eta", np.ones(d["m"].size, bool)), ("not_barrel", ~d["barrel"])):
            r[region] = {"wide": both(d, sel, lo, hi), "narrow": both(d, sel, m0 - nw, m0 + nw), "wide_with_a_decay_point": both(d, sel & d["ok"], lo, hi),
                         "wide_without_a_decay_point": both(d, sel & ~d["ok"], lo, hi)}
            for wn in ("wide", "narrow", "wide_with_a_decay_point"):
                log("%-12s %-10s %-24s before %s ; after %s" % (name, region, wn, fmt(r[region][wn]["before"]), fmt(r[region][wn]["after"])))
        if ref is not None:
            a, b = r["barrel"]["wide"]["before"], ref[name]["barrel"]["wide"]
            ko1[name] = {"pairs_positive": [a["pairs_positive"], b["pairs_positive"]], "pairs_negative": [a["pairs_negative"], b["pairs_negative"]], "S_MeV": [a["S_MeV"], b["S_MeV"]],
                         "pass": bool(abs(a["pairs_positive"] - b["pairs_positive"]) <= 5 and abs(a["pairs_negative"] - b["pairs_negative"]) <= 5 and abs(a["S_MeV"] - b["S_MeV"]) < 0.002)}
        # ---- classes of the decay-length significance, barrel, wide window
        bw = d["barrel"] & inw
        cls = {}
        for cname, f in CLASSES:
            s = d["barrel"] & d["ok"] & f(np.where(d["ok"], d["x"], 0.0))
            cls[cname] = dict(both(d, s, lo, hi), share_of_the_window=float((s & inw).sum() / max(bw.sum(), 1)))
        s = d["barrel"] & ~d["ok"]
        cls["no_decay_point"] = dict(both(d, s, lo, hi), share_of_the_window=float((s & inw).sum() / max(bw.sum(), 1)))
        r["barrel_classes_wide"] = cls
        for cname, v in cls.items():
            log("      barrel, %-15s share %.3f : before %s ; after %s" % (cname, v["share_of_the_window"], fmt(v["before"]), fmt(v["after"])))
        # ---- bins of the decay length
        lb = []
        for a, b in zip(LBINS[:-1], LBINS[1:]):
            s = d["barrel"] & d["ok"] & (np.where(d["ok"], d["L"], -1.0) >= a) & (np.where(d["ok"], d["L"], -1.0) < b)
            v = both(d, s, lo, hi)
            sw = s & inw
            corr = d["m"][sw] - d["mc"][sw]
            cs = float(1e3 * (corr[d["dphi"][sw] > 0].mean() - corr[d["dphi"][sw] < 0].mean())) if (sw & (d["dphi"] > 0)).sum() > 20 and (sw & (d["dphi"] < 0)).sum() > 20 else None
            lb.append(dict(v, L_cm=[a, b], pairs=int(sw.sum()), split_of_the_correction_MeV=cs))
            log("      barrel, L %.2f-%.2f cm (%7d pairs): before %s ; after %s ; split of the correction itself %s MeV"
                % (a, b, sw.sum(), fmt(v["before"]), fmt(v["after"]), ("%+.3f" % cs) if cs is not None else "-"))
        r["barrel_L_bins_wide"] = lb
        # ---- the distribution of L / sigma_L, barrel, wide window
        xs = d["x"][bw & d["ok"]]
        edges = np.linspace(-20.0, 60.0, 161)
        q = np.quantile(xs, [0.15865, 0.5, 0.84135]) if xs.size > 100 else [np.nan] * 3
        r["L_over_sigma"] = {"edges": edges.tolist(), "counts": np.histogram(xs, edges)[0].tolist(), "below_range": int((xs < -20).sum()), "above_range": int((xs >= 60).sum()),
                             "median": float(q[1]), "half_central_68": float(0.5 * (q[2] - q[0])), "sigma_L_median_cm": float(np.nanmedian(d["sig"][bw & d["ok"]])) if xs.size else None}
        log("      barrel, wide: L/sigma_L median %+.3f, half of the central 68%% %.3f ; sigma_L median %.4f cm" % (q[1], 0.5 * (q[2] - q[0]), r["L_over_sigma"]["sigma_L_median_cm"] or float("nan")))
        # ---- what the correction does to the mean and the variance, by the outermost muon's |eta|
        imp = []
        for a, b in zip(ETAB[:-1], ETAB[1:]):
            s = (d["outer"] >= a) & (d["outer"] < b)
            sw = s & inw
            row = {"outer_abs_eta": [a, b], "pairs_positive": int((sw & (d["dphi"] > 0)).sum()), "pairs_negative": int((sw & (d["dphi"] < 0)).sum()),
                   "share_displaced": float((sw & d["ok"] & (np.where(d["ok"], d["x"], 0.0) >= 5.0)).sum() / max(sw.sum(), 1)), "share_with_a_decay_point": float((sw & d["ok"]).sum() / max(sw.sum(), 1)),
                   "wide_before": moments(d["m"][s], lo, hi), "wide_after": moments(d["mc"][s], lo, hi),
                   "narrow_before": moments(d["m"][s], m0 - nw, m0 + nw), "narrow_after": moments(d["mc"][s], m0 - nw, m0 + nw), "split_wide": both(d, s, lo, hi)}
            imp.append(row)
            if row["wide_before"] and row["narrow_before"]:
                log("      outer |eta| %.1f-%.1f: pairs %d / %d, displaced share %.3f ; wide mean %+.3f MeV, variance x %.4f ; narrow mean %+.3f MeV, variance x %.4f ; S before %s, after %s"
                    % (a, b, row["pairs_positive"], row["pairs_negative"], row["share_displaced"], 1e3 * (row["wide_after"]["mean_GeV"] - row["wide_before"]["mean_GeV"]),
                       row["wide_after"]["variance_GeV2"] / row["wide_before"]["variance_GeV2"], 1e3 * (row["narrow_after"]["mean_GeV"] - row["narrow_before"]["mean_GeV"]),
                       row["narrow_after"]["variance_GeV2"] / row["narrow_before"]["variance_GeV2"], fmt(row["split_wide"]["before"]), fmt(row["split_wide"]["after"])))
        r["by_outer_eta"] = imp
        # ---- barrel, both orderings together: all pairs before, all pairs after, and the prompt-like pairs alone
        pl = d["barrel"] & d["ok"] & (np.abs(np.where(d["ok"], d["x"], 99.0)) < 2.0)
        r["barrel_pooled"] = {"narrow_before": moments(d["m"][d["barrel"]], m0 - nw, m0 + nw), "narrow_after": moments(d["mc"][d["barrel"]], m0 - nw, m0 + nw),
                              "narrow_prompt_like_only": moments(d["m"][pl], m0 - nw, m0 + nw), "wide_before": moments(d["m"][d["barrel"]], lo, hi),
                              "wide_after": moments(d["mc"][d["barrel"]], lo, hi), "wide_prompt_like_only": moments(d["m"][pl], lo, hi)}
        bp = r["barrel_pooled"]
        if bp["narrow_before"] and bp["narrow_prompt_like_only"]:
            log("      barrel, both orderings, narrow window: variance after / before %.4f ; prompt-like only / before %.4f ; mean after - before %+.3f MeV ; prompt-like - before %+.3f MeV"
                % (bp["narrow_after"]["variance_GeV2"] / bp["narrow_before"]["variance_GeV2"], bp["narrow_prompt_like_only"]["variance_GeV2"] / bp["narrow_before"]["variance_GeV2"],
                   1e3 * (bp["narrow_after"]["mean_GeV"] - bp["narrow_before"]["mean_GeV"]), 1e3 * (bp["narrow_prompt_like_only"]["mean_GeV"] - bp["narrow_before"]["mean_GeV"])))
        # ---- thirds of the pair's pT, barrel
        ptp = d["ptp"]
        if bw.sum() > 300:
            q = np.quantile(ptp[bw], [1.0 / 3.0, 2.0 / 3.0])
            th = {"edges_GeV": [float(v) for v in q]}
            for tn, s in (("low", ptp < q[0]), ("mid", (ptp >= q[0]) & (ptp < q[1])), ("high", ptp >= q[1])):
                s = s & d["barrel"]
                th[tn] = dict(both(d, s, lo, hi), share_displaced=float((s & inw & d["ok"] & (np.where(d["ok"], d["x"], 0.0) >= 5.0)).sum() / max((s & inw).sum(), 1)))
                log("      barrel, pair pT %-4s (edges %.1f, %.1f GeV): displaced share %.3f ; before %s ; after %s" % (tn, q[0], q[1], th[tn]["share_displaced"], fmt(th[tn]["before"]), fmt(th[tn]["after"])))
            r["barrel_by_pair_pt_wide"] = th
            # ---- added after the first full run (post hoc, no prediction attached): the same thirds, and classes of the opening
            #      angle, for the pairs WITH a decay point only - classes that do not select on the measured decay length
            okb = d["barrel"] & d["ok"]
            thd = {"edges_GeV": [float(v) for v in q]}
            for tn, s in (("low", ptp < q[0]), ("mid", (ptp >= q[0]) & (ptp < q[1])), ("high", ptp >= q[1])):
                thd[tn] = both(d, s & okb, lo, hi)
                log("      barrel, with a decay point, pair pT %-4s: before %s ; after %s" % (tn, fmt(thd[tn]["before"]), fmt(thd[tn]["after"])))
            r["barrel_by_pair_pt_wide_with_a_decay_point"] = thd
            ad = {}
            for a, b in ((0.0, 0.15), (0.15, 0.25), (0.25, 0.60), (0.60, math.pi)):
                s = okb & (np.abs(d["dphi"]) >= a) & (np.abs(d["dphi"]) < b)
                ad["%.2f-%.2f" % (a, b)] = both(d, s, lo, hi)
                log("      barrel, with a decay point, |D_phi| %.2f-%.2f: before %s ; after %s" % (a, b, fmt(ad["%.2f-%.2f" % (a, b)]["before"]), fmt(ad["%.2f-%.2f" % (a, b)]["after"])))
            r["barrel_by_abs_dphi_wide_with_a_decay_point"] = ad
        # ---- spectra for the figure
        edges = np.linspace(lo, hi, NH + 1)
        b_ = d["barrel"]
        b_ = d["barrel"] & d["ok"]                             # the spectra are those of the pairs with a decay point
        r["barrel_spectra"] = {"edges": edges.tolist(), "pairs": "barrel, with a decay point",
                               "before_positive": np.histogram(d["m"][b_ & (d["dphi"] > 0)], edges)[0].tolist(), "before_negative": np.histogram(d["m"][b_ & (d["dphi"] < 0)], edges)[0].tolist(),
                               "after_positive": np.histogram(d["mc"][b_ & (d["dphi"] > 0)], edges)[0].tolist(), "after_negative": np.histogram(d["mc"][b_ & (d["dphi"] < 0)], edges)[0].tolist()}
        out[name] = r
    # ---- known answers and predictions
    if ref is not None:
        out["KO1"] = dict(ko1, **{"pass": bool(all(v["pass"] for v in ko1.values()))})
        log("KO1: " + json.dumps(out["KO1"]))
    J, P, U, Z = out["J/psi"], out["psi(2S)"], out["Upsilon(1S)"], out["Z"]
    hw = U["L_over_sigma"]["half_central_68"]
    out["KO3"] = {"upsilon_half_central_68_of_L_over_sigma": hw, "pass": bool(0.8 <= hw <= 1.5)}
    T = {}
    g = lambda s: (s["S_MeV"] if s else float("nan"))
    T["PA1"] = {"S_MeV": g(J["barrel_classes_wide"]["prompt_like"]["before"]), "hit": bool(abs(g(J["barrel_classes_wide"]["prompt_like"]["before"])) < 1.0)}
    T["PA2"] = {"S_MeV": g(J["barrel_classes_wide"]["displaced"]["before"]), "hit": bool(g(J["barrel_classes_wide"]["displaced"]["before"]) < -10.0)}
    T["PA3"] = {"S_MeV": g(J["barrel"]["wide_with_a_decay_point"]["after"]), "hit": bool(abs(g(J["barrel"]["wide_with_a_decay_point"]["after"])) < 0.8)}
    T["PA4"] = {"S_MeV": g(P["barrel"]["wide_with_a_decay_point"]["after"]), "hit": bool(abs(g(P["barrel"]["wide_with_a_decay_point"]["after"])) < 1.0)}
    rat = [abs(g(v["after"])) / abs(g(v["before"])) if v["before"] and v["after"] else float("nan") for v in J["barrel_L_bins_wide"]]
    T["PA5"] = {"after_over_before": rat, "hit": bool(sum(1 for v in rat if v == v and v < 0.25) >= 4)}
    mv = [abs(g(X[reg]["wide"]["after"]) - g(X[reg]["wide"]["before"])) / X[reg]["wide"]["before"]["error_MeV"] if X[reg]["wide"]["before"] and X[reg]["wide"]["after"] else float("nan")
          for X, reg in ((U, "barrel"), (Z, "all_eta"))]
    T["PA6"] = {"moves_in_errors": mv, "hit": bool(all(v == v and v < 1.0 for v in mv))}
    bp = J["barrel_pooled"]
    vr = bp["narrow_after"]["variance_GeV2"] / bp["narrow_before"]["variance_GeV2"] if bp["narrow_before"] and bp["narrow_after"] else float("nan")
    T["PA7"] = {"variance_after_over_before": vr, "hit": bool(0.94 <= vr <= 0.99)}
    row = J["by_outer_eta"][3]
    dm = 1e3 * (row["wide_after"]["mean_GeV"] - row["wide_before"]["mean_GeV"]) if row["wide_before"] and row["wide_after"] else float("nan")
    T["PA8"] = {"mean_after_minus_before_MeV": dm, "hit": bool(0.3 <= dm <= 3.0)}
    out["tests"] = T
    log("KO3: " + json.dumps(out["KO3"]))
    log("predictions: " + json.dumps(T))
    json.dump(out, open(os.path.join(HERE, "dc_origin%s.json" % ("_smoke" if SMOKE else "")), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
