# -*- coding: utf-8 -*-
"""Candidate rules for choosing the window of the kappa statistic, and what each does on toys with a known answer.

Label: probe, sandbox; toys only.  No real data's kappa is read here.  Ziqing, 2026-12-03: "kappa 的规则你写给我我来定".

A rule gets one cell's scan (rows from the widest window to the narrowest; fields name, n_sigma, kappa, sigma,
null_sd_next, null_sd_to_ref) and returns the name of a window or None.  The candidates:

  fixed_1p5    always the window of 1.5 sigma68 (added after the first run, to complete the fixed family; the first
               run's table for the other four rules is unchanged by it: the toys are drawn before the rules are applied).
  fixed_2      always the window of 2 sigma68.  Looks at no data.
  fixed_2p5    always the window of 2.5 sigma68 (the smallest statistical spread in the toys).  Looks at no data.
  plateau      walk from the widest window to narrower ones; take the first window whose kappa differs from the next
               narrower one by at most 3 times the spread that difference has when there is no tail.  Windows narrower
               than 1.5 sigma68 are not taken; if no window qualifies, None.
  reference    take the widest window whose kappa agrees with the 1.5 sigma68 window's within 3 times the no-tail
               spread of that difference; if none does, None.
"3 times" is the project's 99.7 percent.  None means: the window's variance cannot give a kappa for this cell.

The evaluation: per cell and world, 200 toys (ks_toys.py's construction; solver nodes 0, 0.06, 0.12, 0.18, truth
0.09), each rule applied to each toy.  Worlds: no tail; 1 percent and 3 percent of a symmetric tail (Gaussian,
120 MeV); 1 percent and 3 percent of a one-sided tail (exponential, 60 MeV).  The no-tail spreads the rules use come
from a separate set of 200 no-tail toys (another seed).  Reported per rule and world, pooled over the four cells with
pair |eta| < 1.2 and over the four beyond: mean of (kappa - 0.09), spread, root mean square error, share of None,
mean n_sigma of the chosen window.

Written before the run (2026-12-03; probability):
  R1 (0.7)  with no tail the two data-dependent rules pick a window wider than 2.5 sigma68 in more than half of the
            toys of the four |eta| < 1.2 cells, and their spread there is larger than fixed_2p5's.
  R2 (0.6)  with a 3 percent symmetric tail, plateau's root mean square error in those cells is larger than fixed_2's
            (it stops too early: consecutive windows differ by less than the threshold while the bias is still large).
  R3 (0.6)  no rule has a root mean square error below 0.008 in the 3 percent symmetric world, any cell group.
usage: python -B ks_rules.py -> ks_rules.json
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ks_lib as L  # noqa: E402

N_MIN, K_SIGMA, REF = 1.5, 3.0, "n1.50"


def fixed(name):
    def rule(rows):
        return name if any(r["name"] == name for r in rows) else None
    return rule


def plateau(rows):
    for a, b in zip(rows[:-1], rows[1:]):
        if a["n_sigma"] < N_MIN:
            break
        if a["null_sd_next"] is not None and abs(a["kappa"] - b["kappa"]) <= K_SIGMA * a["null_sd_next"]:
            return a["name"]
    return None


def reference(rows):
    ref = next((r for r in rows if r["name"] == REF), None)
    if ref is None:
        return None
    for r in rows:
        if r["name"] == REF:
            break
        if r["null_sd_to_ref"] is not None and abs(r["kappa"] - ref["kappa"]) <= K_SIGMA * r["null_sd_to_ref"]:
            return r["name"]
    return None


RULES = {"fixed_1p5": fixed("n1.50"), "fixed_2": fixed("n2.00"), "fixed_2p5": fixed("n2.50"), "plateau": plateau, "reference": reference}
WORLDS = {"no tail": None, "symmetric 1%": (0.01, "gauss", 0.120), "symmetric 3%": (0.03, "gauss", 0.120),
          "one-sided 1%": (0.01, "low", 0.060), "one-sided 3%": (0.03, "low", 0.060)}
NODES, K_INDEX, SHIFT_TRUE, NTOY = (0, 2, 4, 6), 3, -0.002, 200


def toy_scans(inp, c, G, mu, rng):
    """kappa per available window for NTOY toys: array (NTOY, n_windows)."""
    cell = inp["cells"][c]
    names = [n for n in L.WNAMES if n in G["windows"]]
    K, S = np.empty((NTOY, len(names))), np.empty((NTOY, len(names)))
    for t in range(NTOY):
        os_t, ss_t = rng.poisson(mu).astype(float), rng.poisson(cell["ss"]).astype(float)
        for i, n in enumerate(names):
            st = L.window_stats(inp, os_t, ss_t, cell["k"], G["windows"][n][0])
            r = L.kappa_from_window(st, G["windows"][n], G["kn"])
            K[t, i], S[t, i] = r["kappa"], r["sigma"]
    return names, K, S


def main():
    t0 = time.time()
    inp = L.load()
    ktrue = float(inp["kgrid"][K_INDEX])
    win = (inp["centres"] > 2.95) & (inp["centres"] < 3.25)
    rng_null, rng = np.random.default_rng(20261232), np.random.default_rng(20261234)
    picks = {w: {r: {"low": [], "high": []} for r in RULES} for w in WORLDS}
    for c in L.CELLS:
        cell = inp["cells"][c]
        G = L.model_grids(inp, c, NODES)
        n_sig = float(cell["os"][win].sum() - (cell["k"] * cell["ss"])[win].sum())
        bkg = np.clip(cell["k"], 0.0, None) * cell["ss"]
        mu0 = L.truth_signal(inp, G["cums"], K_INDEX, SHIFT_TRUE, n_sig) + bkg
        names, K0, _ = toy_scans(inp, c, G, mu0, rng_null)
        with np.errstate(invalid="ignore"):
            nul_next = np.nanstd(K0[:, :-1] - K0[:, 1:], axis=0, ddof=1)
            iref = names.index(REF)
            nul_ref = np.nanstd(K0 - K0[:, [iref]], axis=0, ddof=1)
        nsig = [G["windows"][n][0] / G["sigma68"] for n in names]
        grp = "low" if c in (2, 3, 7, 8) else "high"
        for wname, tail in WORLDS.items():
            mu = L.truth_signal(inp, G["cums"], K_INDEX, SHIFT_TRUE, n_sig, tail) + bkg
            _, K, S = toy_scans(inp, c, G, mu, rng)
            for t in range(NTOY):
                rows = [{"name": names[i], "n_sigma": nsig[i], "kappa": K[t, i], "sigma": S[t, i],
                         "null_sd_next": (float(nul_next[i]) if i < len(names) - 1 else None),
                         "null_sd_to_ref": (float(nul_ref[i]) if i != iref else None)} for i in range(len(names)) if np.isfinite(K[t, i])]
                for rname, rule in RULES.items():
                    ch = rule(rows)
                    if ch is None:
                        picks[wname][rname][grp].append((np.nan, np.nan))
                    else:
                        j = names.index(ch)
                        picks[wname][rname][grp].append((K[t, j], nsig[j]))
        print("cell %2d done, %.0f s" % (c, time.time() - t0), flush=True)
    out = {"label": "probe, sandbox; toys only", "kappa_true": ktrue, "n_toy": NTOY, "rules": list(RULES), "worlds": {k: (list(v) if v else None) for k, v in WORLDS.items()},
           "n_min": N_MIN, "k_sigma": K_SIGMA, "reference": REF, "table": {}}
    for grp, label in (("low", "cells 2, 3, 7, 8 (pair |eta| < 1.2)"), ("high", "cells 12, 13, 17, 18")):
        print("\n%s:  mean of (kappa - 0.09), spread, root mean square error (all x 1e3) | share None | mean n_sigma chosen" % label)
        print("  %-14s " % "world" + "".join("%-33s" % r for r in RULES))
        for wname in WORLDS:
            line = "  %-14s " % wname
            for rname in RULES:
                a = np.array(picks[wname][rname][grp])
                k, n = a[:, 0], a[:, 1]
                good = np.isfinite(k)
                bias = float(np.mean(k[good]) - ktrue) if good.any() else float("nan")
                sd = float(np.std(k[good], ddof=1)) if good.sum() > 1 else float("nan")
                rec = {"bias": bias, "spread": sd, "rmse": float(np.hypot(bias, sd)), "share_none": float(1 - good.mean()),
                       "mean_n_sigma": float(np.mean(n[good])) if good.any() else float("nan"),
                       "share_wider_than_2p5": float(np.mean(n[good] > 2.55)) if good.any() else float("nan")}
                out["table"].setdefault(grp, {}).setdefault(wname, {})[rname] = rec
                line += "%+6.1f %5.1f %5.1f |%4.2f|%5.2f   " % (1e3 * bias, 1e3 * sd, 1e3 * rec["rmse"], rec["share_none"], rec["mean_n_sigma"])
            print(line)
    T = out["table"]
    tests = {"R1": bool(T["low"]["no tail"]["plateau"]["share_wider_than_2p5"] > 0.5 and T["low"]["no tail"]["reference"]["share_wider_than_2p5"] > 0.5
                       and T["low"]["no tail"]["plateau"]["spread"] > T["low"]["no tail"]["fixed_2p5"]["spread"]
                       and T["low"]["no tail"]["reference"]["spread"] > T["low"]["no tail"]["fixed_2p5"]["spread"]),
             "R2": bool(T["low"]["symmetric 3%"]["plateau"]["rmse"] > T["low"]["symmetric 3%"]["fixed_2"]["rmse"]),
             "R3": bool(all(T[g]["symmetric 3%"][r]["rmse"] >= 0.008 for g in ("low", "high") for r in RULES))}
    out["tests"], out["wall_s"] = tests, time.time() - t0
    print("\n", tests, " %.0f s" % (time.time() - t0))
    with open(os.path.join(HERE, "ks_rules.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
