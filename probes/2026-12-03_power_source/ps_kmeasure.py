# -*- coding: utf-8 -*-
"""How much background do the Z rows with soft muons really hold?  A measurement that does not use k (probe; CPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

ps_power.py found that putting the same-sign estimate of the background (k = 1.5) into the model takes 0.08 off the
profiled power, and that the rows would accept p = 1 only if the share in the groups with soft muons were about five
times that estimate (the objective at p = 1 is a parabola in k with its minimum near k = 7).  k was measured only in
the anchor cells (1.27 to 1.61), which have hard muons; an opposite-sign-only background among soft pairs would not
show in the same-sign count.  This script measures the share from the SHAPE of the opposite-sign mass spectrum
inside the window, per class of groups (classes by the two muons' mean pT, the edges of ps_power.py's table):

    regions      L = [81, 86),  P = [86, 96),  H = [96, 101)       (hard edges; L + P + H = the window)
    shares       o_R = OS_R / OS_window (data),  s_R = model_R / model_window (the chain's pairs at B, weights A x T x U),
                 b_R = SS_R / SS_window (the same-sign pairs: the background's shape)
    mixture      o_R = (1 - f) s_R + f b_R   ->   f_R = (s_R - o_R) / (s_R - b_R)   for R = P, L, H
    then         k_R = f_R x OS_window / SS_window
The peak region gives the best number (the signal is 87 percent there, the background half).  The two wings test the
model's line shape: L is fed by radiation, H by the resolution's tail and the Breit-Wigner.  The model's mass is taken
without the kernel's simulated map (m_off) and, as a measure of how much the line shape matters, with it (m_on).

Written before the run (2026-12-03; probability):
  PK1 (0.6) lowest class (mean pT below 32.7 GeV): the share from the peak region is between 4 and 12 percent
            (k between 0.9 and 2.6), i.e. the same-sign estimate is about right and the rows' appetite for k near 7
            is not background.
  PK2 (0.5) in that class the three regions agree: f_L and f_H within 2 of their statistical errors of f_P.
  PK3 (0.7) with the map on instead of off, f_P of the lowest class moves by less than 1 percent (absolute).
usage: python -B ps_kmeasure.py -> ps_kmeasure.json
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import ps_data as D  # noqa: E402

NE, NP, NBIN = D.NE, D.NP, D.NBIN
NK = NE * NE * NP
EDGES = np.array([81.0, 86.0, 96.0, 101.0])
CLASSES = ((0.0, 26.0), (26.0, 32.7), (32.7, 38.9), (38.9, 43.8), (43.8, 45.3), (45.3, 200.0))
CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_chain_s1.npz"


def key_of(rows):
    iep, jp, ien, jn = np.unravel_index(rows, (NE, NP, NE, NP))
    return (iep * NE + ien) * NP + (jn - jp) % NP


def fill(out, rows, m, w):
    reg = np.digitize(m, EDGES) - 1
    ok = (reg >= 0) & (reg < 3)
    out += np.bincount(reg[ok] * NK + key_of(rows[ok]), weights=w[ok], minlength=3 * NK).reshape(3, NK)


def main():
    os_, ss = np.zeros((3, NK)), np.zeros((3, NK))
    for v, m in D.parts("dimuon_pairs_v1", 81.0, 101.0, False):
        fill(os_, D.os_rows(v)[0], m, np.ones(m.size))
    for v, m in D.parts("dimuon_pairs_ss_v1", 81.0, 101.0, False):
        half = np.full(m.size, 0.5)
        fill(ss, D.row_of(v["eta1"], v["phi1"], v["eta2"], v["phi2"]), m, half)
        fill(ss, D.row_of(v["eta2"], v["phi2"], v["eta1"], v["phi1"]), m, half)
    z = np.load(CACHE)
    rows, w = z["row"].astype(np.int64), z["w"].astype(np.float64)
    mod = {}
    for name in ("m_off", "m_on"):
        mod[name] = np.zeros((3, NK))
        fill(mod[name], rows, z[name].astype(np.float64), w)
    d = np.load(os.path.join(HERE, "ps_data.npz"))
    kall = key_of(np.arange(NBIN))
    agg = lambda a: np.bincount(kall, weights=a, minlength=NK)
    n0 = agg(d["z_os"][0])
    with np.errstate(divide="ignore", invalid="ignore"):
        pt = (agg(d["z_os"][1]) + agg(d["z_os"][2])) / (2.0 * n0)
    out = {"label": "probe, sandbox", "regions": {"L": [81, 86], "P": [86, 96], "H": [96, 101]}, "classes": []}
    print("class of groups (mean muon pT)   OS pairs   SS/OS    share from P        from L        from H     (map on: P)   k from P   share at k = 1.5")
    for lo, hi in CLASSES:
        sel = (n0 > 0) & (pt >= lo) & (pt < hi)
        o, b = os_[:, sel].sum(axis=1), ss[:, sel].sum(axis=1)
        No, Nb = o.sum(), b.sum()
        rec = {"pt_lo": lo, "pt_hi": hi, "groups": int(sel.sum()), "OS": float(No), "SS": float(Nb), "SS_over_OS": float(Nb / No)}
        for name in ("m_off", "m_on"):
            mm = mod[name][:, sel].sum(axis=1)
            s_, o_, b_ = mm / mm.sum(), o / No, b / Nb
            f = (s_ - o_) / (s_ - b_)
            # statistical error: binomial on o_R and on b_R (the model's own counting error is much smaller)
            eo, eb = np.sqrt(o_ * (1 - o_) / No), np.sqrt(b_ * (1 - b_) / Nb)
            ef = np.sqrt((eo / (s_ - b_)) ** 2 + (f * eb / (s_ - b_)) ** 2)
            rec[name] = {"model_share": s_.tolist(), "data_share": o_.tolist(), "ss_share": b_.tolist(), "f": f.tolist(), "f_err": ef.tolist(),
                         "k_from_P": float(f[1] * No / Nb), "k_err": float(ef[1] * No / Nb)}
        a, c = rec["m_off"], rec["m_on"]
        out["classes"].append(rec)
        print("  %5.1f to %5.1f GeV (%3d groups) %9.0f  %.4f   %.4f +- %.4f   %.4f +- %.4f   %.4f +- %.4f   (%.4f)   %5.2f +- %.2f   %.4f"
              % (lo, min(hi, 68.0), rec["groups"], No, Nb / No, a["f"][1], a["f_err"][1], a["f"][0], a["f_err"][0], a["f"][2], a["f_err"][2], c["f"][1],
                 a["k_from_P"], a["k_err"], 1.5 * Nb / No))
    lowest = [r for r in out["classes"] if r["pt_hi"] <= 32.7]
    No = sum(r["OS"] for r in lowest)
    fP = sum(r["OS"] * r["m_off"]["f"][1] for r in lowest) / No
    fPon = sum(r["OS"] * r["m_on"]["f"][1] for r in lowest) / No
    r0 = lowest[0]["m_off"]
    out["lowest_two_classes"] = {"f_P": fP, "f_P_map_on": fPon, "k_from_P": fP * No / sum(r["SS"] for r in lowest)}
    out["tests"] = {"PK1": bool(0.04 <= fP <= 0.12),
                    "PK2": bool(all(abs(r["m_off"]["f"][i] - r["m_off"]["f"][1]) < 2 * np.hypot(r["m_off"]["f_err"][i], r["m_off"]["f_err"][1]) for r in lowest for i in (0, 2))),
                    "PK3": bool(abs(fPon - fP) < 0.01)}
    print("groups below 32.7 GeV together: share from the peak region %.4f (map on %.4f), k = %.2f" % (fP, fPon, out["lowest_two_classes"]["k_from_P"]))
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "ps_kmeasure.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
