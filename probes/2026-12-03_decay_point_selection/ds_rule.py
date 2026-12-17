# -*- coding: utf-8 -*-
"""Which pairs "cannot be moved", and what each number in the rule does (probe; CPU; data only).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  No model and no fit enter here.

Decision (Ziqing 2026-12-03: "move; drop the ones that cannot be moved").  For the J/psi and the psi(2S) each muon's
phi is moved to the decay point of the pair, and the pairs that cannot be moved are dropped.  The sandbox that the
decision was taken on (../2026-12-03_displaced_charmonium/dc_origin.py, decay_point) called a pair movable when
    |dxy| < 50 cm and 0 < dxyErr < 10 cm for both muons,   |sin(phi2 - phi1)| > 1e-3,   pair pT > 0.
Three of these numbers (50 cm, 10 cm, 1e-3) were picked by hand as guards.  A rule of the data treatment may not rest
on numbers picked by hand, so this script asks of each: what does it remove, and does the sample depend on it?

What -999 means (source read 2026-12-03: AOD2NanoAODOutreachTool, src/AOD2NanoAOD.cc, master branch; the file does not
say which version made records 12365 and 12366):
    auto trk = it->globalTrack();  if (trk.isNonnull()) { dxy = trk->dxy(pv); dxyErr = trk->d0Error(); } else { -999 }
    pv = position of the first offline primary vertex; muons are stored when pT > 3 GeV, with no other requirement.
So a muon has a stored impact parameter if and only if it has a global track (tracker track + muon-chamber track fitted
together).  A muon found only by matching a tracker track to chamber segments has none.

Questions:
 Q1  Of the pairs called "not movable", how many lack a global track on a muon, how many have both tracks but fail a
     guard on the size or the error of dxy, and how many only have |sin(phi2 - phi1)| <= 1e-3?
 Q2  Does the sample depend on where the guards on dxy and its error sit?  (Cumulative counts against the guard.)
 Q3  The nearly parallel pairs (|sin| <= 1e-3, both impact parameters stored): how large is the move they would need?
     For such a pair the decay point along the flight line is undetermined, but so is its effect: with a decay length
     L along the pair's flight direction, phi_i' = phi_i - q_i KB L / pT_i  and
         d(m^2) = pT1 pT2 [2 sin(D) d + d^2] (to second order),   d = KB L (1/pT1 + 1/pT2),   D = phi2 - phi1.
     If the move is far below the row errors (0.03 to 0.1 MeV per J/psi group row), these pairs need no move and no
     drop: they are kept with the stored phi.
 Q4  What noise does the move add to a pair that decays on the beam line?  (Upsilon(1S); J/psi with |L/sigma_L| < 2.)
 Q5  Just above the guard the decay point is poorly determined and the move is noisy; the noise enters m^2 squared
     (the d^2 term above), a bias upward.  How large, as a function of |sin(D)|?

Selection, windows and regions: those of dc_origin.py (exactly two muons, opposite sign, pT > 3.5 GeV, |eta| < 2.4;
onia: softer muon >= 8 GeV, harder >= 13 GeV; wide windows; stored mass for the window).  Barrel: both |eta| < 1.2.

Written before any run of this script (2026-12-03; probability):
  KR1 (known answer)  pairs in the wide window and pairs with a decay point, barrel, equal dc_shares.json exactly:
       J/psi 1,378,750 / 1,204,600 ; psi(2S) 106,204 / 88,043 ; Upsilon(1S) 141,658 / 132,317.
  KR2 (known answer)  for every muon in the three files: dxy == -999 if and only if dxyErr == -999.
  KR3 (known answer)  J/psi, barrel, wide: pairs with both impact parameters inside the old guards but
       |sin(phi2 - phi1)| <= 1e-3:  3,894  (dc_shares.json: 174,150 without a decay point, 97.764% of them lacking a
       usable impact parameter), within 2.
  PR1 (0.65)  J/psi, all eta, wide, pairs with both impact parameters stored: fewer than 1,000 pairs (5e-4 of them)
       have max |dxy| >= 1 cm or max dxyErr >= 0.1 cm.  (A J/psi from a b hadron decays within millimetres:
       beta gamma c tau = (30 / 5.3) x 0.045 cm = 0.25 cm, and dxy = L x sin(angle to the flight) is smaller still.)
  PR2 (0.60)  same sample: between the guards 1 cm and 50 cm on |dxy| (and 0.1 cm and 10 cm on the error) lie fewer
       than 300 pairs: the sample does not depend on where in that range the guard sits.
  PR3 (0.75)  the nearly parallel J/psi pairs (all eta, wide), with an assumed L = 0.2 cm (a long b-hadron flight):
       99% of them would move by less than 0.1 MeV in mass.
  PR4 (0.60)  Upsilon(1S), barrel, wide, pairs with a decay point: half the central 68.27% interval of (moved mass -
       stored mass) is below 0.3 MeV; J/psi, barrel, wide, |L/sigma_L| < 2: between 0.1 and 1.0 MeV.
  PR5 (0.55)  J/psi pairs lacking a global track (all eta, wide): exactly one muon lacks it in at least 90%, and that
       muon is the softer one in 55% to 80%.
  PR6 (0.60)  J/psi, barrel, wide, prompt-like pairs (|L/sigma_L| < 2): the mean of (moved mass - stored mass) for
       1e-3 < |sin(D)| < 3e-3 is positive and below 3 MeV; for |sin(D)| > 0.03 its absolute value is below 0.02 MeV.
usage: python -B ds_rule.py -> ds_rule.json
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
import dc_origin as O  # noqa: E402
from dc_common import mass  # noqa: E402

KB = O.KB
GUARD_D = (0.1, 0.2, 0.5, 1.0, 2.0, 4.4, 10.0, 50.0, 100.0)          # cm, cumulative counts of max |dxy| >= guard
GUARD_E = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 10.0, 100.0)        # cm, cumulative counts of max dxyErr >= guard
SBINS = (0.0, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)                # |sin(phi2 - phi1)|
L_ASSUMED = (0.2, 1.0)                                               # cm
SHARES = os.path.join(PROBES, "2026-12-03_displaced_charmonium", "dc_shares.json")


def half68(x):
    q = np.quantile(x, [0.158655, 0.841345])
    return 0.5 * float(q[1] - q[0])


def one(raw, cfg):
    m = raw["m"]
    keep = (m >= cfg["wide"][0]) & (m < cfg["wide"][1])
    if cfg["steps"]:
        keep &= (np.minimum(raw["pt1"], raw["pt2"]) >= 8.0) & (np.maximum(raw["pt1"], raw["pt2"]) >= 13.0)
    g = lambda k: raw[k][keep].astype(np.float64)
    m, pt1, pt2, e1, e2, f1, f2, q1 = g("m"), g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
    r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
    barrel = (np.abs(e1) < 1.2) & (np.abs(e2) < 1.2)
    st1, st2 = r1 != -999.0, r2 != -999.0                       # the muon has a global track
    both = st1 & st2
    v = O.decay_point(pt1, f1, pt2, f2, q1, r1, r2, s1, s2)
    ok, valid = v["ok"], v["valid"]
    sinD = np.abs(np.sin(f2 - f1))
    soft1 = pt1 < pt2
    out = {}
    for region, sel in (("all_eta", np.ones(m.size, bool)), ("barrel", barrel)):
        n = int(sel.sum())
        miss1 = sel & ~both & (st1 ^ st2)
        soft_missing = miss1 & (np.where(soft1, ~st1, ~st2))
        dmax, emax = np.maximum(np.abs(r1), np.abs(r2)), np.maximum(s1, s2)
        b = sel & both
        r = {"pairs": n, "both_global_tracks": int(b.sum()), "one_muon_without": int(miss1.sum()), "of_those_the_softer_muon": int(soft_missing.sum()),
             "both_muons_without": int((sel & ~st1 & ~st2).sum()), "old_rule_with_a_decay_point": int((sel & ok).sum()),
             "both_tracks_but_old_guard_on_dxy_or_error_fails": int((b & ~valid).sum()), "both_tracks_guards_pass_but_nearly_parallel": int((b & valid & ~ok).sum()),
             "max_abs_dxy_at_least_cm": {("%g" % t): int((b & (dmax >= t)).sum()) for t in GUARD_D}, "max_error_at_least_cm": {("%g" % t): int((b & (emax >= t)).sum()) for t in GUARD_E},
             "error_not_positive": int((b & ((s1 <= 0) | (s2 <= 0))).sum()),
             "dxy_at_least_1cm_or_error_at_least_0p1cm": int((b & ((dmax >= 1.0) | (emax >= 0.1))).sum()),
             "between_the_guards": int((b & (((dmax >= 1.0) & (dmax < 50.0)) | ((emax >= 0.1) & (emax < 10.0))) & valid).sum()),
             "error_quantiles_cm": [float(x) for x in np.quantile(emax[b], [0.5, 0.9, 0.99, 0.999, 0.9999])] if b.sum() > 100 else None,
             "abs_dxy_quantiles_cm": [float(x) for x in np.quantile(dmax[b], [0.5, 0.9, 0.99, 0.999, 0.9999])] if b.sum() > 100 else None,
             "share_D_positive": None}
        # ---- Q3: the nearly parallel pairs: the move an assumed decay length would make
        par = b & valid & ~ok
        if par.sum() > 20:
            px, py = pt1 * np.cos(f1) + pt2 * np.cos(f2), pt1 * np.sin(f1) + pt2 * np.sin(f2)
            mv = {}
            for L in L_ASSUMED:
                a1 = f1 - q1 * KB * L / pt1                    # both muons leave the same point a path L further on (parallel tracks)
                a2 = f2 + q1 * KB * L / pt2
                dm = 1e3 * (mass(pt1, e1, a1, pt2, e2, a2) - m)[par]
                mv["L_%gcm" % L] = {"median_abs_MeV": float(np.median(np.abs(dm))), "q99_abs_MeV": float(np.quantile(np.abs(dm), 0.99)), "max_abs_MeV": float(np.abs(dm).max()), "mean_MeV": float(dm.mean())}
            r["nearly_parallel_move_if_displaced"] = mv
        # ---- Q4, Q5: what the move does to prompt-like pairs
        with np.errstate(invalid="ignore"):
            x = np.where(ok, v["L"] / np.where(ok & (v["sig"] > 0), v["sig"], 1.0), np.nan)
        mc = np.where(ok, mass(pt1, e1, v["f1v"], pt2, e2, v["f2v"]), m)
        dm = 1e3 * (mc - m)
        pl = sel & ok & (np.abs(np.where(ok, x, 99.0)) < 2.0)
        al = sel & ok
        r["move_all_with_a_decay_point"] = {"pairs": int(al.sum()), "half68_MeV": half68(dm[al]), "rms_MeV": float(dm[al].std()), "mean_MeV": float(dm[al].mean())} if al.sum() > 100 else None
        r["move_prompt_like"] = {"pairs": int(pl.sum()), "half68_MeV": half68(dm[pl]), "rms_MeV": float(dm[pl].std()), "mean_MeV": float(dm[pl].mean())} if pl.sum() > 100 else None
        by = []
        for a, c in zip(SBINS[:-1], SBINS[1:]):
            s = pl & (sinD > a) & (sinD <= c)
            by.append({"abs_sin_D": [a, c], "pairs": int(s.sum()), "share_of_prompt_like": float(s.sum() / max(pl.sum(), 1)),
                       "mean_MeV": float(dm[s].mean()) if s.sum() > 20 else None, "mean_error_MeV": float(dm[s].std() / math.sqrt(s.sum())) if s.sum() > 20 else None,
                       "half68_MeV": half68(dm[s]) if s.sum() > 20 else None})
        r["move_prompt_like_by_abs_sin_D"] = by
        r["share_of_pairs_by_abs_sin_D"] = [float((sel & (sinD > a) & (sinD <= c)).sum() / max(n, 1)) for a, c in zip(SBINS[:-1], SBINS[1:])]
        out[region] = r
    ka2 = bool(np.array_equal(raw["dxy1"] == -999.0, raw["dxyErr1"] == -999.0) and np.array_equal(raw["dxy2"] == -999.0, raw["dxyErr2"] == -999.0))
    return out, ka2


def main():
    log = lambda s: print(s, flush=True)
    out = {"label": "probe, sandbox; data only", "KB_GeV_per_cm": KB}
    raw, ka2 = {}, {}
    for name, cfg in O.RES.items():
        if cfg["file"] not in raw:
            raw[cfg["file"]] = O.load(cfg["file"])
        out[name], ka2[cfg["file"]] = one(raw[cfg["file"]], cfg)
        for region in ("all_eta", "barrel"):
            r = out[name][region]
            n = r["pairs"]
            log("%-12s %-8s pairs %8d | both global tracks %8d (%.4f) | one muon without %7d (softer in %.3f) | both without %5d | both tracks, guard on dxy/error fails %5d | nearly parallel %5d (%.4f)"
                % (name, region, n, r["both_global_tracks"], r["both_global_tracks"] / n, r["one_muon_without"], r["of_those_the_softer_muon"] / max(r["one_muon_without"], 1),
                   r["both_muons_without"], r["both_tracks_but_old_guard_on_dxy_or_error_fails"], r["both_tracks_guards_pass_but_nearly_parallel"], r["both_tracks_guards_pass_but_nearly_parallel"] / n))
            log("      max |dxy| >= guard [cm]: %s" % " ; ".join("%s: %d" % kv for kv in r["max_abs_dxy_at_least_cm"].items()))
            log("      max error >= guard [cm]: %s ; error <= 0: %d" % (" ; ".join("%s: %d" % kv for kv in r["max_error_at_least_cm"].items()), r["error_not_positive"]))
            if r["error_quantiles_cm"]:
                log("      quantiles 50 / 90 / 99 / 99.9 / 99.99%%: max error %s cm ; max |dxy| %s cm" % (" ".join("%.4f" % x for x in r["error_quantiles_cm"]), " ".join("%.4f" % x for x in r["abs_dxy_quantiles_cm"])))
            if "nearly_parallel_move_if_displaced" in r:
                log("      nearly parallel, if displaced: " + " ; ".join("%s: median %.4f, 99%% %.4f, max %.4f MeV" % (k, w["median_abs_MeV"], w["q99_abs_MeV"], w["max_abs_MeV"]) for k, w in r["nearly_parallel_move_if_displaced"].items()))
            for key in ("move_all_with_a_decay_point", "move_prompt_like"):
                if r[key]:
                    log("      %-28s pairs %8d : half of the central 68%% %.4f MeV, rms %.3f MeV, mean %+.4f MeV" % (key, r[key]["pairs"], r[key]["half68_MeV"], r[key]["rms_MeV"], r[key]["mean_MeV"]))
            log("      prompt-like, by |sin D|: " + " ; ".join("(%g, %g] %d: %s" % (w["abs_sin_D"][0], w["abs_sin_D"][1], w["pairs"], ("%+.4f +- %.4f, half68 %.3f" % (w["mean_MeV"], w["mean_error_MeV"], w["half68_MeV"])) if w["mean_MeV"] is not None else "-")
                                                           for w in r["move_prompt_like_by_abs_sin_D"]))
    # ---- known answers and predictions
    sh = json.load(open(SHARES, encoding="utf-8"))
    k1 = {}
    for name in ("J/psi", "psi(2S)", "Upsilon(1S)"):
        a, b = out[name]["barrel"], sh["%s | barrel" % name]
        k1[name] = {"pairs": [a["pairs"], b["pairs"]], "with_a_decay_point": [a["old_rule_with_a_decay_point"], b["pairs_with_decay_point"]],
                    "pass": bool(a["pairs"] == b["pairs"] and a["old_rule_with_a_decay_point"] == b["pairs_with_decay_point"])}
    out["KR1"] = dict(k1, **{"pass": bool(all(w["pass"] for w in k1.values()))})
    out["KR2"] = {"per_file": ka2, "pass": bool(all(ka2.values()))}
    J, U = out["J/psi"], out["Upsilon(1S)"]
    n3 = J["barrel"]["both_tracks_guards_pass_but_nearly_parallel"]
    out["KR3"] = {"pairs": n3, "expected": 3894, "pass": bool(abs(n3 - 3894) <= 2)}
    T = {}
    ja = J["all_eta"]
    T["PR1"] = {"pairs": ja["dxy_at_least_1cm_or_error_at_least_0p1cm"], "of": ja["both_global_tracks"], "hit": bool(ja["dxy_at_least_1cm_or_error_at_least_0p1cm"] < 1000)}
    T["PR2"] = {"pairs_between_the_guards": ja["between_the_guards"], "hit": bool(ja["between_the_guards"] < 300)}
    q99 = ja["nearly_parallel_move_if_displaced"]["L_0.2cm"]["q99_abs_MeV"]
    T["PR3"] = {"q99_abs_move_MeV_at_L_0p2cm": q99, "hit": bool(q99 < 0.1)}
    hu, hj = U["barrel"]["move_all_with_a_decay_point"]["half68_MeV"], J["barrel"]["move_prompt_like"]["half68_MeV"]
    T["PR4"] = {"upsilon_half68_MeV": hu, "jpsi_prompt_like_half68_MeV": hj, "hit": bool(hu < 0.3 and 0.1 <= hj <= 1.0)}
    one_, soft = ja["one_muon_without"], ja["of_those_the_softer_muon"]
    f1, fs = one_ / max(one_ + ja["both_muons_without"], 1), soft / max(one_, 1)
    T["PR5"] = {"exactly_one_muon": f1, "softer_muon": fs, "hit": bool(f1 >= 0.9 and 0.55 <= fs <= 0.80)}
    by = J["barrel"]["move_prompt_like_by_abs_sin_D"]
    near, far = by[1], [w for w in by if w["abs_sin_D"][0] >= 3e-2 and w["mean_MeV"] is not None]
    T["PR6"] = {"mean_MeV_just_above_the_guard": near["mean_MeV"], "largest_abs_mean_MeV_beyond_0p03": max(abs(w["mean_MeV"]) for w in far),
                "hit": bool(near["mean_MeV"] is not None and 0.0 < near["mean_MeV"] < 3.0 and max(abs(w["mean_MeV"]) for w in far) < 0.02)}
    out["tests"] = T
    for k in ("KR1", "KR2", "KR3"):
        log("%s: %s" % (k, json.dumps(out[k])))
    log("predictions: " + json.dumps(T))
    json.dump(out, open(os.path.join(HERE, "ds_rule.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
