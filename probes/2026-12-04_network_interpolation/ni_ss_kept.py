# -*- coding: utf-8 -*-
"""How many pairs the rule keeps, by mass: opposite-sign against same-sign (probe; data only; CPU).

Label: probe; my check (Fable).  The rule (Ziqing 2026-12-03): J/psi and psi(2S) data have each muon's phi moved to
the decay point, pairs that cannot be moved are dropped; "cannot be moved" = at least one muon without a stored
impact parameter, i.e. without a global track.  The background of the spectrum fits is taken from same-sign pairs.
This script counts, in the charmonium range, above the trigger steps (softer muon >= 8, harder >= 13 GeV) and in the
eight cells: the fraction kept by mass for opposite-sign and same-sign pairs, how many of the two muons lack the
track, and the opening of the pairs.
No prediction was written for these numbers: they were first seen while building ni_data.py.
Reads D:/otus_program_data/dimuon_dxy_v1/charm_*.npz and dimuon_dxy_v1_ss/charm_*.npz -> ni_ss_kept.json and
figures/2026-12-04_network_interpolation/pairs_kept_by_the_rule.png
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_heldout_interpolation"))
import ho_common as H  # noqa: E402  (puts the repository's src on the path)
from otus_fastsim.anchors import cells as grid  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
FIG = os.path.join(ROOT, "figures", "2026-12-04_network_interpolation")
BLUE, ORANGE, MUTE, SURF, INK, INK2, GRID = "#2a78d6", "#eb6834", "#8a8984", "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
EDGES = np.linspace(2.6, 4.1, 31)


def load(folder):
    out = {}
    for tag in "BC":
        z = np.load(os.path.join(folder, "charm_%s.npz" % tag))
        for k in z.files:
            out.setdefault(k, []).append(z[k])
    d = {k: np.concatenate(v) for k, v in out.items()}
    g = lambda k: d[k].astype(np.float64)
    cell = grid.assign(g("pt1"), g("eta1"), g("pt2"), g("eta2"))["cell"]
    sel = np.isin(cell, H.ONIA_CELLS) & (np.minimum(g("pt1"), g("pt2")) >= 8.0) & (np.maximum(g("pt1"), g("pt2")) >= 13.0)
    has = lambda r, s: (np.abs(g(r)) < 50.0) & (g(s) > 0) & (g(s) < 10.0)
    h1, h2 = has("dxy1", "dxyErr1")[sel], has("dxy2", "dxyErr2")[sel]
    dphi = (g("phi1") - g("phi2") + np.pi) % (2 * np.pi) - np.pi
    dr = np.hypot(g("eta1") - g("eta2"), dphi)[sel]
    return {"m": g("m")[sel], "n_with_track": h1.astype(int) + h2.astype(int), "dR": dr}


def main():
    os.makedirs(FIG, exist_ok=True)
    S = {"opposite-sign": load("D:/otus_program_data/dimuon_dxy_v1"), "same-sign": load("D:/otus_program_data/dimuon_dxy_v1_ss")}
    out = {"label": "probe; data only", "edges_GeV": EDGES.tolist(), "samples": {}}
    for name, d in S.items():
        inr = (d["m"] >= EDGES[0]) & (d["m"] < EDGES[-1])
        m, k, dr = d["m"][inr], d["n_with_track"][inr], d["dR"][inr]
        a = np.histogram(m, EDGES)[0].astype(float)
        kp = np.histogram(m[k == 2], EDGES)[0].astype(float)
        out["samples"][name] = {"pairs": int(m.size), "kept": int((k == 2).sum()), "kept_fraction": float((k == 2).mean()),
                                "one_muon_without_track": float((k == 1).mean()), "both_without_track": float((k == 0).mean()),
                                "mean_dR_kept": float(dr[k == 2].mean()), "mean_dR_one_without_track": float(dr[k == 1].mean()),
                                "all_by_mass": a.tolist(), "kept_by_mass": kp.tolist()}
        print("%-14s pairs %8d  kept %.3f  one muon without a global track %.3f  both %.3f  mean dR: kept %.2f, one without %.2f"
              % (name, m.size, (k == 2).mean(), (k == 1).mean(), (k == 0).mean(), dr[k == 2].mean(), dr[k == 1].mean()))
    json.dump(out, open(os.path.join(HERE, "ni_ss_kept.json"), "w", encoding="utf-8"), indent=1)
    xc = 0.5 * (EDGES[1:] + EDGES[:-1])
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    fig.patch.set_facecolor(SURF)
    for a in ax:
        a.set_facecolor(SURF)
        a.grid(True, color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(colors=INK2, labelsize=9)
        a.set_xlabel("pair mass [GeV] (stored directions)", fontsize=9, color=INK2)
        for m0, lab in ((3.0969, "J/$\\psi$"), (3.6861, "$\\psi$(2S)")):
            a.axvline(m0, color=GRID, lw=6, alpha=0.9, zorder=0)
    for (name, col) in (("opposite-sign", BLUE), ("same-sign", ORANGE)):
        s = out["samples"][name]
        a_, k_ = np.array(s["all_by_mass"]), np.array(s["kept_by_mass"])
        ax[0].step(xc, a_, where="mid", color=col, lw=1.2, alpha=0.45)
        ax[0].step(xc, k_, where="mid", color=col, lw=2.0, label="%s: kept %.0f%% of %s pairs" % (name, 100 * s["kept_fraction"], format(s["pairs"], ",")))
        fr = k_ / a_
        ax[1].errorbar(xc, fr, yerr=np.sqrt(fr * (1 - fr) / a_), fmt="o", ms=4, color=col, elinewidth=1.2, label=name)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("pairs per 50 MeV", fontsize=9, color=INK2)
    ax[0].set_title("Thin: all pairs.  Thick: both muons have a global track", fontsize=10, color=INK, loc="left")
    ax[0].legend(fontsize=8, frameon=False, loc="upper right")
    ax[1].set_ylim(0, 1)
    ax[1].set_ylabel("fraction kept by the rule", fontsize=9, color=INK2)
    ax[1].set_title("Fraction of pairs the rule keeps", fontsize=10, color=INK, loc="left")
    ax[1].legend(fontsize=8, frameon=False, loc="center right")
    fig.suptitle("Charmonium range, above the trigger steps, eight cells: what the rule 'both muons have a global track' keeps (grey bands: the two peaks)",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    p = os.path.join(FIG, "pairs_kept_by_the_rule.png")
    fig.savefig(p, dpi=140, facecolor=SURF)
    print(p)


if __name__ == "__main__":
    main()
