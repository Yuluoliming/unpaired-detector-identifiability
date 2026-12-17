# -*- coding: utf-8 -*-
"""The mass split between the two charge orderings in phi, straight from the pairs, for four resonances (probe; CPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  No model and no fit enter here.

Why.  Step two of the network route on data (nd_step2.py) leaves the J/psi group rows unclosed.  nd_resid.py locates
it: in the groups whose two muons sit in neighbouring phi bins the data's J/psi mass is about 1.8 MeV below the model
when the negative muon is at the larger phi and about 1.9 MeV above when it is at the smaller phi, and the split grows
with the window (2.7, 3.8, 4.5, 5.8 MeV at 1.5, 2, 2.5 sigma68 and the frozen window).  A response that acts on the
curvature only (the kernel, the twelve parameters, the four fields) cannot produce a split by the ordering.
Two candidate origins, which differ in what they predict for other resonances:
  (A) displaced J/psi (from b hadrons): the muons' directions are given at the closest approach to the beam line, not
      at the decay point; over the flight path the field rotates the two tracks in opposite senses, so the opening
      angle is over- or under-estimated according to the ordering.  Rough size: rotation per muon 0.3 B L / pT, about
      3e-4 rad for a b hadron's mean flight, times a displaced fraction of 0.3 to 0.5, gives a relative mass shift of
      about 6e-4 at the J/psi's opening angle: the size seen.  Predicts: psi(2S) the same; Upsilon and Z nothing.
  (B) a detector effect (a charge-odd bias of the direction at the vertex): predicts a split for every resonance,
      falling with the opening angle (Upsilon(1S): about a third of the J/psi's relative split, i.e. several MeV).

What is measured.  Pairs: exactly two muons, opposite sign, pT > 3.5 GeV, |eta| < 2.4; for the three onia also softer
muon >= 8 GeV and harder >= 13 GeV (the J/psi's selection of this project).  Signed opening angle
    D_phi = phi(mu-) - phi(mu+), wrapped to (-pi, pi].
Statistic, per resonance and window (hard edges):  S = mean mass of the pairs with D_phi > 0  minus  mean mass of the
pairs with D_phi < 0, with its error from the two sample variances; no background subtraction (a background whose
mass spectrum does not depend on the ordering only dilutes S by one minus its share; the share from two side bands,
straight line, counts only, is reported next to S).
Main reading: both muons with |eta| < 1.2, where the two orderings are equally populated (in the end caps one
ordering is up to 6.6 times rarer in the J/psi data, so the background share differs between the orderings).
Windows (GeV): J/psi 2.95-3.25 (frozen) and m0 +- 0.06;  psi(2S) 3.5661-3.8061 (the table of 2026-11-29) and
m0 +- 0.06;  Upsilon(1S) 9.2103-9.7103 and m0 +- 0.12;  Z 81-101 and m0 +- 5.
Side bands for the share: J/psi m0 -+ [0.17, 0.26);  psi(2S) 3.4461-3.5661 and 3.8061-3.9261;  Upsilon(1S) 8.90-9.10
and 9.75-9.85 (the upper one sits between the 1S and the 2S; the share is rough);  Z: same-sign pairs times 1.5.

Written before the run (2026-12-03; probability):
  PO1 (0.9)   J/psi, barrel, frozen window: S between -6 and -2 MeV.
  PO2 (0.75)  J/psi, barrel: |S| in the +-60 MeV window is below 0.75 of |S| in the frozen window (tails carry it).
  PO3 (0.65)  psi(2S), barrel, 3.5661-3.8061: S negative, |S| between 0.8 and 5 MeV.
  PO4 (0.65)  Upsilon(1S), barrel, 9.2103-9.7103: |S| below 2.5 of its errors (origin A).  A negative S beyond 2.5
              errors would speak for origin B.
  PO5 (0.5)   Z, all eta, 81-101: S negative and beyond 2 of its errors (the hint in the fit's Z rows).
usage: python -B nd_ordering.py -> nd_ordering.json
"""
import glob
import json
import math
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets")
RES = {"J/psi": dict(m0=3.0969, wide=(2.95, 3.25), narrow=0.06, read=(2.80, 3.40), steps=True, bands=((2.8369, 2.9269), (3.2669, 3.3569))),
       "psi(2S)": dict(m0=3.6861, wide=(3.5661, 3.8061), narrow=0.06, read=(3.44, 3.93), steps=True, bands=((3.4461, 3.5661), (3.8061, 3.9261))),
       "Upsilon(1S)": dict(m0=9.4603, wide=(9.2103, 9.7103), narrow=0.12, read=(8.90, 9.86), steps=True, bands=((8.90, 9.10), (9.75, 9.85))),
       "Z": dict(m0=91.1876, wide=(81.0, 101.0), narrow=5.0, read=(81.0, 101.0), steps=False, bands=None)}
NH = 60


def read(name, cfg, same_sign=False):
    out = {k: [] for k in ("m", "dphi", "barrel", "pt_pair")}
    for p in sorted(glob.glob(os.path.join(DS, name, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], float)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= cfg["read"][0]) & (m < cfg["read"][1])
            v = {k: np.asarray(d[k], float)[keep] for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")}
            m = m[keep]
        acc = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4)
        if cfg["steps"]:
            acc &= (np.minimum(v["pt1"], v["pt2"]) >= 8.0) & (np.maximum(v["pt1"], v["pt2"]) >= 13.0)
        v = {k: a[acc] for k, a in v.items()}
        pos1 = v["q1"] > 0
        fp, fn = np.where(pos1, v["phi1"], v["phi2"]), np.where(pos1, v["phi2"], v["phi1"])
        dphi = (fn - fp + math.pi) % (2.0 * math.pi) - math.pi
        px = v["pt1"] * np.cos(v["phi1"]) + v["pt2"] * np.cos(v["phi2"])
        py = v["pt1"] * np.sin(v["phi1"]) + v["pt2"] * np.sin(v["phi2"])
        out["m"].append(m[acc])
        out["dphi"].append(dphi)
        out["barrel"].append((np.abs(v["eta1"]) < 1.2) & (np.abs(v["eta2"]) < 1.2))
        out["pt_pair"].append(np.hypot(px, py))
    return {k: np.concatenate(a) for k, a in out.items()}


def split(m, dphi, lo, hi):
    w = (m >= lo) & (m < hi)
    a, b = m[w & (dphi > 0)], m[w & (dphi < 0)]
    if a.size < 50 or b.size < 50:
        return None
    S = a.mean() - b.mean()
    err = math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    vr = a.var(ddof=1) / b.var(ddof=1)
    vr_err = vr * math.sqrt(2.0 / (a.size - 1) + 2.0 / (b.size - 1))          # Gaussian approximation
    return {"pairs_positive": int(a.size), "pairs_negative": int(b.size), "S_MeV": 1e3 * S, "error_MeV": 1e3 * err, "S_in_errors": S / err,
            "mean_positive_GeV": float(a.mean()), "mean_negative_GeV": float(b.mean()), "variance_ratio_positive_over_negative": vr, "variance_ratio_error": vr_err}


def main():
    out = {"label": "probe, sandbox; no model, no fit"}
    for name, cfg in RES.items():
        d = read("dimuon_pairs_v1", cfg)
        m0, (lo, hi), nw = cfg["m0"], cfg["wide"], cfg["narrow"]
        r = {"pairs_read": int(d["m"].size)}
        for region, sel in (("barrel", d["barrel"]), ("all_eta", np.ones(d["m"].size, bool)), ("not_barrel", ~d["barrel"])):
            m, dp = d["m"][sel], d["dphi"][sel]
            inw = (m >= lo) & (m < hi)
            if cfg["bands"] is not None:
                (a0, a1), (b0, b1) = cfg["bands"]
                nl, nh = np.sum((m >= a0) & (m < a1)), np.sum((m >= b0) & (m < b1))
                dens_l, dens_h, cl, chh = nl / (a1 - a0), nh / (b1 - b0), 0.5 * (a0 + a1), 0.5 * (b0 + b1)
                mid = 0.5 * (lo + hi)
                share = float((dens_l + (dens_h - dens_l) * (mid - cl) / (chh - cl)) * (hi - lo) / max(inw.sum(), 1))
            else:
                ss = read("dimuon_pairs_ss_v1", cfg)
                ssel = ss["barrel"] if region == "barrel" else (np.ones(ss["m"].size, bool) if region == "all_eta" else ~ss["barrel"])
                share = float(1.5 * np.sum((ss["m"][ssel] >= lo) & (ss["m"][ssel] < hi)) / max(inw.sum(), 1))
            r[region] = {"background_share_wide_window": share, "wide": split(m, dp, lo, hi), "narrow": split(m, dp, m0 - nw, m0 + nw)}
            if region == "barrel":
                cls = {}
                for a, b in ((0.0, 0.15), (0.15, 0.25), (0.25, 0.60), (0.60, math.pi)):
                    s = (np.abs(dp) >= a) & (np.abs(dp) < b)
                    cls["%.2f-%.2f" % (a, b)] = split(m[s], dp[s], lo, hi)
                r["barrel_by_abs_dphi_wide"] = cls
                ptp = d["pt_pair"][sel]
                q = np.quantile(ptp[inw], [1.0 / 3.0, 2.0 / 3.0]) if inw.sum() > 300 else [0.0, 0.0]
                r["barrel_by_pair_pt_wide"] = {"edges_GeV": [float(v) for v in q],
                                               "low": split(m[ptp < q[0]], dp[ptp < q[0]], lo, hi), "mid": split(m[(ptp >= q[0]) & (ptp < q[1])], dp[(ptp >= q[0]) & (ptp < q[1])], lo, hi),
                                               "high": split(m[ptp >= q[1]], dp[ptp >= q[1]], lo, hi)}
                edges = np.linspace(lo, hi, NH + 1)
                r["barrel_spectra"] = {"edges": edges.tolist(), "positive": np.histogram(m[dp > 0], edges)[0].tolist(), "negative": np.histogram(m[dp < 0], edges)[0].tolist()}
        out[name] = r
        for region in ("barrel", "all_eta", "not_barrel"):
            for wn in ("wide", "narrow"):
                s = r[region][wn]
                if s:
                    print("%-12s %-10s %-6s: S = %+8.3f +- %.3f MeV (%+5.1f errors; %+.2e of the mass) ; pairs %d / %d ; variance ratio %.3f +- %.3f ; background share (wide) %.3f"
                          % (name, region, wn, s["S_MeV"], s["error_MeV"], s["S_in_errors"], 1e-3 * s["S_MeV"] / m0, s["pairs_positive"], s["pairs_negative"],
                             s["variance_ratio_positive_over_negative"], s["variance_ratio_error"], r[region]["background_share_wide_window"]), flush=True)
        for k, s in r["barrel_by_abs_dphi_wide"].items():
            if s:
                print("      barrel, |D_phi| %s: S = %+8.3f +- %.3f MeV ; pairs %d / %d" % (k, s["S_MeV"], s["error_MeV"], s["pairs_positive"], s["pairs_negative"]), flush=True)
        for k in ("low", "mid", "high"):
            s = r["barrel_by_pair_pt_wide"][k]
            if s:
                print("      barrel, pair pT %-4s (edges %s GeV): S = %+8.3f +- %.3f MeV" % (k, " ".join("%.1f" % v for v in r["barrel_by_pair_pt_wide"]["edges_GeV"]), s["S_MeV"], s["error_MeV"]), flush=True)
    J, P, U, Z = out["J/psi"], out["psi(2S)"], out["Upsilon(1S)"], out["Z"]
    T = {}
    s = J["barrel"]["wide"]["S_MeV"]
    T["PO1"] = {"S_MeV": s, "hit": bool(-6.0 <= s <= -2.0)}
    T["PO2"] = {"narrow_over_wide": abs(J["barrel"]["narrow"]["S_MeV"]) / abs(s), "hit": bool(abs(J["barrel"]["narrow"]["S_MeV"]) < 0.75 * abs(s))}
    s = P["barrel"]["wide"]["S_MeV"]
    T["PO3"] = {"S_MeV": s, "hit": bool(s < 0 and 0.8 <= abs(s) <= 5.0)}
    T["PO4"] = {"S_in_errors": U["barrel"]["wide"]["S_in_errors"], "hit": bool(abs(U["barrel"]["wide"]["S_in_errors"]) < 2.5)}
    T["PO5"] = {"S_in_errors": Z["all_eta"]["wide"]["S_in_errors"], "hit": bool(Z["all_eta"]["wide"]["S_in_errors"] < -2.0)}
    out["tests"] = T
    print("predictions:", json.dumps(T))
    json.dump(out, open(os.path.join(HERE, "nd_ordering.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
