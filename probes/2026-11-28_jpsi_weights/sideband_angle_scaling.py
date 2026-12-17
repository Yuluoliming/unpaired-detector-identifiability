# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): two follow-ups to sideband_checks.py.

Ziqing, 2026-11-28: "what is the opening angle, and should it simply be half from each sideband, averaged?"

(1) THE SHARES OF THE INTERPOLATION.  "Half and half" is a straight-line interpolation in the mass to the window,
    IF the window's background sits midway between the two sidebands' backgrounds.  The edges say so (centres
    2.80, 3.10, 3.40) but the background falls with the mass, so the mean masses are measured: same-sign pairs
    (no J/psi) in the three regions, per cell, pairs above the trigger steps.  Share of the low sideband
        f_low = (m_high - m_window) / (m_high - m_low).
(2) THE OPENING ANGLE.  dphi = |phi1 - phi2|, the angle between the two muons in the plane transverse to the beam.
    For two muons m^2 = 2 pT1 pT2 (cosh(deta) - cos(dphi)), about pT1 pT2 (deta^2 + dphi^2) when both are small:
    at fixed muon pT the angle is proportional to the mass.  So a sideband pair carried to the window's mass has
        dphi' = dphi x m_target / m_pair,
    with nothing else changed (the pair pT changes at second order in the angle).  Two targets: 3.10 (the window's
    centre) and a mass drawn from the same-sign pairs of the window (same cell).  Test without a model, as in
    sideband_checks.py: the same-sign window against what the same-sign sidebands predict.
    Then through the chain of the fourth version and the kernel: half and half with the angle scaled, against
    half and half and against the main (pooled) one; mean mass and variance per cell in the data's errors.

Written before looking (2026-11-28, 21:20):
 A1  f_low lies between 0.47 and 0.53 in all eight cells.  Probability 0.8.
 A2  scaling to 3.10 lowers the same-sign chi2 of the opening angle (half and half) by more than half in both
     groups of cells.  Probability 0.6.
 A3  drawn masses and 3.10 give chi2 within 30% of each other.  Probability 0.6.
 A4  through the kernel, the scaled version differs from half and half by less than 0.32 in every cell.
     Probability 0.6.

usage: python -B sideband_angle_scaling.py     (GPU)
"""
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sideband_checks as SB  # noqa: E402

V4, W1, W2, V3, GG, P1, CELLS, Y7, J_CELLS, KEYS = SB.V4, SB.W1, SB.W2, SB.V3, SB.GG, SB.P1, SB.CELLS, SB.Y7, SB.J_CELLS, SB.KEYS
CENTRE = 3.10
GROUPS = (("low", (2, 7, 12, 17)), ("high", (3, 8, 13, 18)))


def load_regions_with_mass(folder):
    DK = P1.DK
    i = lambda a: int(round((a - DK.JLO) / DK.JW))
    out = {}
    for p in sorted(glob.glob(os.path.join(os.path.dirname(DK.PAIRS), folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            bj = np.floor((m - DK.JLO) / DK.JW).astype(np.int64)
            reg = np.full(bj.size, 9)
            reg[(bj >= i(2.95)) & (bj < i(3.25))] = 0
            reg[(bj >= i(SB.LOW[0])) & (bj < i(SB.LOW[1]))] = -1
            reg[(bj >= i(SB.HIGH[0])) & (bj < i(SB.HIGH[1]))] = 1
            pre = (reg != 9) & (np.asarray(d["nMuon"]) == 2)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
            reg, m = reg[pre], m[pre]
        dv = P1.derived(v)
        ok = np.isin(dv["cell"], P1.ONIA)
        for k, x in dv.items():
            out.setdefault(k, []).append(x[ok])
        out.setdefault("region", []).append(reg[ok])
        out.setdefault("m", []).append(m[ok])
    return {k: np.concatenate(x) for k, x in out.items()}


def drawn_targets(X, SS, rng):
    """For each pair of X: a mass drawn from the same-sign pairs of the window, same cell, above the steps."""
    t = np.full(X["m"].size, CENTRE)
    ab = W1.above(SS) & (SS["region"] == 0)
    for c in J_CELLS:
        pool = SS["m"][ab & (SS["cell"] == c)]
        k = np.flatnonzero(X["cell"] == c)
        if pool.size and k.size:
            t[k] = rng.choice(pool, size=k.size)
    return t


def shares(SS, OS, res):
    ab, abo = W1.above(SS), W1.above(OS)
    print("=== mean mass of the background in the three regions, and the low sideband's share of a straight-line interpolation ===")
    print("cell | same-sign pairs: window, low, high | mean mass: window, low, high | f_low | opposite-sign sidebands: mean mass low, high")
    res["shares"] = {}
    for c in J_CELLS:
        k = ab & (SS["cell"] == c)
        mm = {r: SS["m"][k & (SS["region"] == r)] for r in (0, -1, 1)}
        mw, ml, mh = (float(mm[r].mean()) for r in (0, -1, 1))
        ew, el, eh = (float(mm[r].std() / np.sqrt(mm[r].size)) for r in (0, -1, 1))
        f = (mh - mw) / (mh - ml)
        ef = float(np.hypot(ew, np.hypot(el * f, eh * (1 - f))) / (mh - ml))
        ko = abo & (OS["cell"] == c)
        ol, oh = float(OS["m"][ko & (OS["region"] == -1)].mean()), float(OS["m"][ko & (OS["region"] == 1)].mean())
        res["shares"][str(c)] = {"same_sign_pairs_window_low_high": [int(mm[r].size) for r in (0, -1, 1)], "mean_mass_window_low_high": [mw, ml, mh], "f_low": f, "f_low_error": ef,
                                 "opposite_sign_sidebands_mean_mass_low_high": [ol, oh]}
        print(" %3d | %6d %6d %6d | %.4f %.4f %.4f | %.3f +- %.3f | %.4f %.4f" % (c, mm[0].size, mm[-1].size, mm[1].size, mw, ml, mh, f, ef, ol, oh))


def angle_closure(SS, res, rng):
    ab = W1.above(SS)
    edges = np.arange(0.0, 0.31, 0.03)
    ang = {"as it is": SS["dphi"], "scaled to 3.10": np.where(SS["region"] == 0, SS["dphi"], SS["dphi"] * CENTRE / SS["m"]),
           "scaled to drawn masses": np.where(SS["region"] == 0, SS["dphi"], SS["dphi"] * drawn_targets(SS, SS, rng) / SS["m"])}
    print("\n=== same-sign pairs: the window's opening angle against what the sidebands predict ; chi2 / bins ===")
    print("group | angle of the sideband pairs | pooled | half and half | low only | high only | mean angle: window, low, high")
    res["angle_closure"] = {}
    for g, cells in GROUPS:
        k = ab & np.isin(SS["cell"], cells)
        for name, a in ang.items():
            h = {r: np.histogram(a[k & (SS["region"] == r)], bins=edges)[0].astype(np.float64) for r in (0, -1, 1)}
            n = h[0].sum()
            pred = {"pooled": (h[-1] + h[1]) * n / (h[-1] + h[1]).sum(), "half and half": 0.5 * n * (h[-1] / h[-1].sum() + h[1] / h[1].sum()),
                    "low only": h[-1] * n / h[-1].sum(), "high only": h[1] * n / h[1].sum()}
            vpred = {"pooled": (h[-1] + h[1]) * (n / (h[-1] + h[1]).sum()) ** 2, "half and half": (0.5 * n) ** 2 * (h[-1] / h[-1].sum() ** 2 + h[1] / h[1].sum() ** 2),
                     "low only": h[-1] * (n / h[-1].sum()) ** 2, "high only": h[1] * (n / h[1].sum()) ** 2}
            use = h[0] > 20
            chi = {p: float(np.sum((h[0] - pred[p])[use] ** 2 / (h[0] + vpred[p])[use])) for p in pred}
            means = [float(a[k & (SS["region"] == r)].mean()) for r in (0, -1, 1)]
            res["angle_closure"]["%s | %s" % (g, name)] = {"chi2": chi, "bins": int(use.sum()), "mean_window_low_high": means}
            print(" %-5s | %-24s | %6.1f | %6.1f | %6.1f | %6.1f | / %d bins | %.4f %.4f %.4f" % (g, name, chi["pooled"], chi["half and half"], chi["low only"], chi["high only"], use.sum(), *means))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    rng = np.random.default_rng(74280931)
    OS, SS = load_regions_with_mass("dimuon_pairs_v1"), load_regions_with_mass("dimuon_pairs_ss_v1")
    res = {"line": SB.LINE}
    shares(SS, OS, res)
    angle_closure(SS, res, rng)
    with open(os.path.join(HERE, "sideband_angle_scaling.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    files, M, b, D0, sig = V4.setup()
    del D0
    leak = SB.leak_counts()
    ab = W1.above(OS)
    n = {c: {r: float((ab & (OS["cell"] == c) & (OS["region"] == r)).sum()) for r in (0, -1, 1)} for c in J_CELLS}
    side = OS["region"] != 0
    dphi = {"as it is": OS["dphi"], "to 3.10": np.where(side, OS["dphi"] * CENTRE / OS["m"], OS["dphi"]),
            "to drawn masses": np.where(side, OS["dphi"] * drawn_targets(OS, SS, rng) / OS["m"], OS["dphi"])}

    def data_of(pooled, angle):
        a_lo, a_hi = np.full(20, 0.75), np.full(20, 0.75)
        for c in J_CELLS:
            B, nl, nh = leak[c]["B"], n[c][-1], n[c][1]
            a_lo[c], a_hi[c] = (B / (nl + nh), B / (nl + nh)) if pooled else (0.5 * B / nl, 0.5 * B / nh)
        DD = {k: OS[k] for k in KEYS}
        DD["dphi"] = dphi[angle]
        DD["w"] = np.where(OS["region"] == 0, 1.0, np.where(OS["region"] == -1, -a_lo[OS["cell"]], -a_hi[OS["cell"]]))
        return DD

    kinds = {"main": (True, "as it is"), "half and half": (False, "as it is"), "half and half, angle scaled to 3.10": (False, "to 3.10"),
             "half and half, angle scaled to drawn masses": (False, "to drawn masses")}
    sets = {}
    for kind, (pooled, angle) in kinds.items():
        DD = data_of(pooled, angle)
        c = V4.chain4(DD, M, b, Y7, True)
        sets[kind] = c["w"]
        if kind == "main":
            rec = np.load(os.path.join(HERE, "jpsi_weight_recipe_v4.npz"))
            res["main_against_the_recipe"] = float(np.max(np.abs(c["w"][:V4.N_FIRST] - rec["check_weights_first_rows"])))
            print("\nmain against jpsi_weight_recipe_v4.npz: largest difference of the first rows' weights %.1e" % res["main_against_the_recipe"])
        res[kind] = {"signal": float(DD["w"][W1.above(DD)].sum()), "index_at_30": [float(v) for v in c["r"]["par"][:, 1]], "rounds": c["rounds"], "last_move": c["move"]}
        print("%-44s signal %.0f ; index at 30: %s ; tables: %d rounds, last move %.1e" % (kind, res[kind]["signal"], " ".join("%.2f" % v for v in c["r"]["par"][:, 1]), c["rounds"], c["move"]), flush=True)
    keep = np.flatnonzero(W1.above(M))[:W2.N_USE]
    GG.setup()
    ks = V3.kernel_stats(M, keep, sets, [74210901])
    res["against_main"], res["worst_against_main"] = V4.table(ks, {k: v for k, v in sets.items() if k != "main"}, lambda nme: "main", ks["main"], sig, "variant minus main")
    sc = {k: v for k, v in sets.items() if "scaled" in k}
    res["against_half_and_half"], res["worst_against_half_and_half"] = V4.table(ks, sc, lambda nme: "half and half", ks["main"], sig, "variant minus half and half")
    res["seconds"] = float(time.time() - t0)
    with open(os.path.join(HERE, "sideband_angle_scaling.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
