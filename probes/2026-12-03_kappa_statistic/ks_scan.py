# -*- coding: utf-8 -*-
"""The data's kappa per J/psi cell as a function of the statistic (probe, sandbox).

NOT RUN YET.  The scan reads the real data's kappa in every window, so the rule that picks the window is written
first (pick_window below) and only then is the scan run: a rule written after seeing which window gives the nicest
kappa would not be a rule.

What the scan does, per cell (2, 3, 7, 8, 12, 13, 17, 18):
  windows    frozen (+-150 MeV) and n x sigma68 for n = 4, 3.5, 3, 2.5, 2, 1.5, 1.25, 1 (those inside the frozen window);
             background-subtracted mean and variance, matched by the model's (kappa, shift); the error of kappa is the
             variance's statistical error and the control bands' error of the background scale, in quadrature
  shape      the 30 bins of the frozen window with the background fixed (b = 1) and free
  null       200 toys with no tail (ks_toys.py's world "none", solver nodes 0, 0.06, 0.12, 0.18) give the spread of
             the difference of kappa between one window and the next narrower one when nothing is wrong
  rule       pick_window(rows) -> the window of each cell
Model: all eight kappa nodes (spacing 0.03); kappa is one number for both |eta| groups, the other parameters at
theta_ref with c = s = 0, a free shift of the peak.

Predictions, written before the scan is run (2026-12-03; probability):
  X1 (0.7)  kappa(frozen) - kappa(n2.00) > 0.02 in each of the cells 2, 3, 7, 8.
  X2 (0.5)  |kappa(n2.00) - kappa(n1.50)| is below three null spreads of that difference in at least six cells
            (the curve flattens).
  X3 (0.6)  at n2.00 the cells 2, 3, 7, 8 still disagree: chi2 about their weighted mean above 11.3 (3 dof, 1 percent).
  X4 (0.6)  kappa(shape, b = 1) lies between kappa(n2.00) and kappa(frozen) in at least six cells.
  X5 (0.6)  the inverse-variance mean of kappa(frozen) over the cells 2, 3, 7, 8 is within 0.03 of kbase3's
            kappa_g0 = 0.1346 (this harness against the joint fit; not exact: another background, one kappa, no
            other parameter).
usage: python -B ks_scan.py -> ks_scan.json
       KS_SMOKE=1 python -B ks_scan.py -> ks_scan_smoke.json   (pseudo-data instead of the data, no rule: a wiring check)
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
import ks_rules as RU  # noqa: E402  (the candidate rules; importing it runs nothing)

SEED_NULL, NTOY = 20261232, 200
NODES4, K_INDEX, SHIFT_TRUE = (0, 2, 4, 6), 3, -0.002


def pick_window(rows):
    """Choose the window of ONE cell from its scan.

    rows: the cell's windows from the widest to the narrowest, each a dict with
        name            "frozen", "n4.00", "n3.50", ..., "n1.00"
        n_sigma         half width / sigma68 of the cell (for "frozen": 150 MeV / sigma68)
        kappa, sigma    the data's kappa in that window and its error
        null_sd_next    spread, in toys with no tail, of (kappa here - kappa in the next narrower window);
                        None in the last row
        null_sd_to_ref  the same for (kappa here - kappa in the 1.5 sigma68 window); None in that window's row
    Return the name of the chosen window, or None if no window can be defended.

    The candidates are written in ks_rules.py (RU.RULES) and were compared on toys with known answers
    (ks_rules.json; root mean square error of kappa x 1e3 in the four cells with pair |eta| < 1.2):
                        no tail   1% symmetric   3% symmetric   1% one-sided   3% one-sided
        fixed_1p5         4.6         5.5           10.0            4.8            5.7
        fixed_2           3.3         5.1           12.4            3.7            5.6
        fixed_2p5         3.1         6.5           17.5            4.0            8.3
        plateau           8.8        28.2           34.6           17.5           34.6
        reference         8.8        21.9           20.3           16.5           20.1
    Decided 2026-12-03 (Ziqing: "kappa固定 1.5 / 2 / 2.5 σ₆₈"): fixed windows, no choice that looks at the data.
    Fable's reading, written here before the scan was run on data: the main reading is the window of 2 sigma68
    (the one recommended); 1.5 and 2.5 sigma68 are reported next to it as controls (CONTROLS below).
    """
    return RU.RULES["fixed_2"](rows)


CONTROLS = ("n1.50", "n2.50")


def synthetic(kind):
    """Two made-up scans to show what a rule does before any data is read."""
    names = ["frozen", "n4.00", "n3.50", "n3.00", "n2.50", "n2.00", "n1.50", "n1.25", "n1.00"]
    ns = [5.0, 4.0, 3.5, 3.0, 2.5, 2.0, 1.5, 1.25, 1.0]
    sig = [0.0075, 0.0049, 0.0040, 0.0032, 0.0030, 0.0034, 0.0047, 0.0065, 0.0092]
    nul = [0.0060, 0.0025, 0.0022, 0.0018, 0.0016, 0.0030, 0.0040, 0.0060, None]
    kap = {"plateau": [0.150, 0.122, 0.108, 0.098, 0.092, 0.0905, 0.0898, 0.0910, 0.0890],
           "no plateau": [0.150, 0.138, 0.127, 0.116, 0.105, 0.094, 0.083, 0.072, 0.061]}[kind]
    ref = [0.0080, 0.0045, 0.0040, 0.0035, 0.0035, 0.0036, None, 0.0040, 0.0075]
    return [{"name": a, "n_sigma": b, "kappa": c, "sigma": d, "null_sd_next": e, "null_sd_to_ref": f}
            for a, b, c, d, e, f in zip(names, ns, kap, sig, nul, ref)]


def null_spreads(inp, c, rng):
    """Toy spread of kappa(window i) - kappa(next available window), no tail."""
    cell = inp["cells"][c]
    G = L.model_grids(inp, c, NODES4)
    names = [n for n in L.WNAMES if n in G["windows"]]
    win = (inp["centres"] > 2.95) & (inp["centres"] < 3.25)
    n_sig = float(cell["os"][win].sum() - (cell["k"] * cell["ss"])[win].sum())
    mu = L.truth_signal(inp, G["cums"], K_INDEX, SHIFT_TRUE, n_sig) + np.clip(cell["k"], 0.0, None) * cell["ss"]
    K = np.empty((NTOY, len(names)))
    for t in range(NTOY):
        os_t, ss_t = rng.poisson(mu).astype(float), rng.poisson(cell["ss"]).astype(float)
        for i, n in enumerate(names):
            st = L.window_stats(inp, os_t, ss_t, cell["k"], G["windows"][n][0])
            K[t, i] = L.kappa_from_window(st, G["windows"][n], G["kn"])["kappa"]
    to_ref = np.nanstd(K - K[:, [names.index(RU.REF)]], axis=0, ddof=1)
    return names, np.nanstd(K[:, :-1] - K[:, 1:], axis=0, ddof=1), np.nanstd(K, axis=0, ddof=1), to_ref


def main():
    # KS_SMOKE=1: the whole path on PSEUDO-data (the model at kappa = 0.09, no tail) with no rule; reads no data's kappa
    smoke = os.environ.get("KS_SMOKE") == "1"
    rule = (lambda rows: None) if smoke else pick_window
    if not smoke:
        for kind in ("plateau", "no plateau"):
            print("rule on the made-up scan '%s': %s" % (kind, pick_window(synthetic(kind))))
    t0 = time.time()
    inp = L.load()
    rng = np.random.default_rng(SEED_NULL)
    if smoke:
        srng = np.random.default_rng(20261233)
        win_ = (inp["centres"] > 2.95) & (inp["centres"] < 3.25)
        for c in L.CELLS:
            cell = inp["cells"][c]
            cums = L.model_grids(inp, c)["cums"]
            n_sig = float(cell["os"][win_].sum() - (cell["k"] * cell["ss"])[win_].sum())
            mu = L.truth_signal(inp, cums, K_INDEX, SHIFT_TRUE, n_sig) + np.clip(cell["k"], 0.0, None) * cell["ss"]
            cell["os"], cell["ss"] = srng.poisson(mu).astype(float), srng.poisson(cell["ss"]).astype(float)
    kb3 = json.load(open(os.path.join(L.PROBES, "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    out = {"label": "probe, sandbox; numbers not to be quoted", "cells": {}}
    for c in L.CELLS:
        cell = inp["cells"][c]
        G = L.model_grids(inp, c)
        names, nul, toy_sd, nul_ref = null_spreads(inp, c, rng)
        rows = []
        for i, n in enumerate(names):
            W = G["windows"][n][0]
            st = L.window_stats(inp, cell["os"], cell["ss"], cell["k"], W, cell["B_rel_err"])
            r = L.kappa_from_window(st, G["windows"][n], G["kn"])
            rows.append({"name": n, "half_width_MeV": 1e3 * W, "n_sigma": W / G["sigma68"], "kappa": r["kappa"], "sigma": r["sigma"],
                         "shift_MeV": 1e3 * r["shift"], "edge": r["edge"], "bkg_share": st["bkg_share"], "n_signal": st["n"],
                         "null_sd_next": (float(nul[i]) if i < len(names) - 1 else None), "toy_sd": float(toy_sd[i]),
                         "null_sd_to_ref": (float(nul_ref[i]) if n != RU.REF else None)})
        shapes = {("b1" if not bf else "bfree"): L.shape_fit(inp, cell["os"], cell["ss"], cell["k"], G, bf) for bf in (False, True)}
        chosen = rule([{k: r[k] for k in ("name", "n_sigma", "kappa", "sigma", "null_sd_next", "null_sd_to_ref")} for r in rows])
        out["cells"][str(c)] = {"sigma68_MeV": 1e3 * G["sigma68"], "rows": rows, "shape": shapes, "chosen": chosen}
        print("\ncell %2d   sigma68 %.1f MeV   chosen: %s   (%.0f s)" % (c, 1e3 * G["sigma68"], chosen, time.time() - t0))
        print("   window   W(MeV)  n_sig   kappa    +-      shift(MeV)  bkg share   null spread to next")
        for r in rows:
            print("   %-7s  %5.0f   %4.2f   %.4f  %.4f   %+6.2f      %.3f       %s%s"
                  % (r["name"], r["half_width_MeV"], r["n_sigma"], r["kappa"], r["sigma"], r["shift_MeV"], r["bkg_share"],
                     "-" if r["null_sd_next"] is None else "%.4f" % r["null_sd_next"], "   (edge of the grid)" if r["edge"] else ""))
        for k, s in shapes.items():
            print("   shape %-5s kappa %.4f +- %.4f   chi2 %.1f / %d   b %.3f   shift %+.2f MeV" % (k, s["kappa"], s["sigma"], s["chi2"], s["ndf"], s["b"], 1e3 * s["shift"]))
    # the summary: the main window (2 sigma68), the two controls, the frozen window, and the flag
    get = lambda c, n: next((r for r in out["cells"][str(c)]["rows"] if r["name"] == n), None)
    print("\ncell   frozen (+-150 MeV)     2.5 sigma68        2 sigma68 (main)    1.5 sigma68        shape b=1      |k(2)-k(1.5)| and |k(2.5)-k(2)| in no-tail spreads")
    summ = {}
    for c in L.CELLS:
        r0, r25, r2, r15 = (get(c, n) for n in ("frozen", "n2.50", "n2.00", "n1.50"))
        f1 = abs(r2["kappa"] - r15["kappa"]) / r2["null_sd_next"]
        f2 = abs(r25["kappa"] - r2["kappa"]) / r25["null_sd_next"]
        sb = out["cells"][str(c)]["shape"]["b1"]
        summ[str(c)] = {"frozen": [r0["kappa"], r0["sigma"]], "n2.50": [r25["kappa"], r25["sigma"]], "n2.00": [r2["kappa"], r2["sigma"]],
                        "n1.50": [r15["kappa"], r15["sigma"]], "shape_b1": [sb["kappa"], sb["sigma"], sb["chi2"], sb["ndf"]],
                        "flag_2_vs_1p5": float(f1), "flag_2p5_vs_2": float(f2), "moves_with_window": bool(f1 > 3.0)}
        print("  %2d   %.4f +- %.4f   %.4f +- %.4f   %.4f +- %.4f   %.4f +- %.4f   %.4f +- %.4f   %5.1f   %5.1f%s"
              % (c, r0["kappa"], r0["sigma"], r25["kappa"], r25["sigma"], r2["kappa"], r2["sigma"], r15["kappa"], r15["sigma"], sb["kappa"], sb["sigma"], f1, f2,
                 "   <- kappa moves with the window" if f1 > 3.0 else ""))
    groups = {}
    for gname, cells in (("pair |eta| < 1.2 (cells 2, 3, 7, 8)", (2, 3, 7, 8)), ("pair |eta| >= 1.2 (cells 12, 13, 17, 18)", (12, 13, 17, 18))):
        groups[gname] = {}
        for n in ("frozen", "n2.50", "n2.00", "n1.50"):
            k_ = np.array([summ[str(c)][n][0] for c in cells])
            s_ = np.array([summ[str(c)][n][1] for c in cells])
            mean = float(np.sum(k_ / s_ ** 2) / np.sum(1 / s_ ** 2))
            groups[gname][n] = {"mean": mean, "error": float(1 / np.sqrt(np.sum(1 / s_ ** 2))), "chi2_3dof": float(np.sum(((k_ - mean) / s_) ** 2))}
        print("  %-40s " % gname + "   ".join("%s: %.4f +- %.4f (chi2 %.1f / 3)" % (n, v["mean"], v["error"], v["chi2_3dof"]) for n, v in groups[gname].items()))
    out["summary"], out["groups"] = summ, groups
    # the predictions
    low = (2, 3, 7, 8)
    x1 = all(get(c, "frozen")["kappa"] - get(c, "n2.00")["kappa"] > 0.02 for c in low)
    nflat = 0
    for c in L.CELLS:
        a, b = get(c, "n2.00"), get(c, "n1.50")
        nflat += abs(a["kappa"] - b["kappa"]) < 3.0 * a["null_sd_next"]
    k2 = np.array([get(c, "n2.00")["kappa"] for c in low])
    s2 = np.array([get(c, "n2.00")["sigma"] for c in low])
    mean2 = float(np.sum(k2 / s2 ** 2) / np.sum(1 / s2 ** 2))
    chi_low = float(np.sum(((k2 - mean2) / s2) ** 2))
    nbetween = 0
    for c in L.CELLS:
        lo_, hi_ = sorted([get(c, "n2.00")["kappa"], get(c, "frozen")["kappa"]])
        nbetween += lo_ <= out["cells"][str(c)]["shape"]["b1"]["kappa"] <= hi_
    kf = np.array([get(c, "frozen")["kappa"] for c in low])
    sf = np.array([get(c, "frozen")["sigma"] for c in low])
    meanf = float(np.sum(kf / sf ** 2) / np.sum(1 / sf ** 2))
    tests = {"X1": bool(x1), "X2": bool(nflat >= 6), "X3": bool(chi_low > 11.3), "X4": bool(nbetween >= 6),
             "X5": bool(abs(meanf - kb3["theta"][1]) < 0.03)}
    out.update({"tests": tests, "n_cells_flat_2_to_1p5": int(nflat), "low_eta_n2": {"mean": mean2, "chi2_3dof": chi_low},
                "low_eta_frozen_mean": meanf, "kbase3_kappa_g0": kb3["theta"][1], "n_shape_between": int(nbetween)})
    print("\nlow-|eta| cells at n2.00: mean %.4f, chi2 %.1f / 3 ;  frozen mean %.4f (kbase3 kappa_g0 %.4f)" % (mean2, chi_low, meanf, kb3["theta"][1]))
    print(tests)
    if smoke:
        worst = max(abs(r["kappa"] - 0.09) / r["sigma"] for c in L.CELLS for r in out["cells"][str(c)]["rows"] if r["n_sigma"] >= 1.25)
        out["smoke_worst_pull"] = float(worst)
        print("SMOKE: pseudo-data at kappa 0.09; largest |kappa - 0.09| / sigma over the windows of at least 1.25 sigma68: %.2f (the tests above mean nothing here)" % worst)
    with open(os.path.join(HERE, "ks_scan_smoke.json" if smoke else "ks_scan.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
