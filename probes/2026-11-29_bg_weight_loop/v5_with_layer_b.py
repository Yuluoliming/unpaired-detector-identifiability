# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the J/psi weight, fifth version,
with the background of the window taken from the background layer (b_for_weights.json) instead of
the probe-level same-sign template.  This is one turn of the loop B -> data signal -> spectrum ->
weight -> f -> B.  Copied from jpsi_weights_v5.py on 2026-11-29 03:55 PST; only the B source, the
same-sign variant k_cell, and the output names differ.

Decision of Ziqing, 2026-11-28 ("可以，这样改"): the main result takes half of the window's background from each
sideband, and the opening angle of the sideband pairs is scaled by the mass.  Everything else is the fourth
version (jpsi_weights_v4.py): base weight, spectrum fit, S continuous in |y|, the tables T1 and T2 by turns.

The data's signal, per cell c (pairs above the steps 8 and 13 GeV):
     window  -  a_low(c) x low sideband  -  a_high(c) x high sideband
     a_low = 0.5 B / n_low ,  a_high = 0.5 B / n_high
   B: the background of the window from the same-sign template (share x pairs of the window, as in the fourth
   version); n_low, n_high: the opposite-sign pairs of the sideband, above the steps.
   Why half and half: the window's background lies midway between the sidebands' in mass (share of the low
   sideband by straight-line interpolation 0.505 to 0.513, sideband_angle_scaling.py).
The opening angle of a sideband pair:  dphi' = dphi x target / own mass.
   Why: at fixed muon pT the angle is proportional to the mass (m^2 = 2 pT1 pT2 (cosh deta - cos dphi)).
   target: the quantile rule of sideband_target_mass_rule.py (no random numbers): per cell and sideband the pair
   of mass rank r of n gets the (r + 0.5)/n quantile of the masses of the same-sign pairs of the window in that
   cell.  On same-sign pairs it closes about as well as drawn masses (12.0/10 and 19.5/8 bins against
   9.7 +- 0.9 and 16.1 +- 2.2 over twelve seeds; without scaling 162 and 568).

Cross-checks through the kernel, against the main one: the fourth version (pooled, angle as it is); the
same-sign shape; low sideband only and high sideband only (angle scaled).

Known answers of this script: the fourth-version variant must reproduce jpsi_weight_recipe_v4.npz.  The known
answer of the chain itself (pseudo-data without background) is the fourth version's and is not repeated: the
change is on the data's side only.  NOT covered by any known answer: a pseudo-data set WITH a background whose
kinematics change with the mass.

Written before looking (2026-11-29, 00:05):
 V1  main against the fourth version: largest difference 0.20 to 0.28 (it was 0.24 with the angle as it is).
     Probability 0.8.
 V2  low only against high only, angle scaled, still differ by more than 0.6 in cell 2's variance (1.09 before
     scaling).  Probability 0.7.
 V3  same-sign shape against the main: largest difference between 1.3 and 2.0 (1.72 against the fourth version).
     Probability 0.7.

usage: python -B jpsi_weights_v5.py     (GPU)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "2026-11-28_jpsi_weights"))
import sideband_target_mass_rule as R  # noqa: E402

A = R.A
SB, V4 = A.SB, A.V4
W1, W2, V3, GG, CELLS, Y7, J_CELLS, KEYS = A.W1, A.W2, A.V3, A.GG, A.CELLS, A.Y7, A.J_CELLS, A.KEYS


def data_set(X, ss_window, B, kind="main"):
    """X: rows with KEYS, `region` (0 window, -1 low, +1 high) and `m`.  ss_window: {"cell", "m"} of the same-sign
    pairs of the window.  B: {cell: background of the window}.  Returns the rows with `w` and the scaled angle,
    and the factors."""
    ab = W1.above(X)
    a_lo, a_hi = np.zeros(20), np.zeros(20)
    for c in J_CELLS:
        nl, nh = float((ab & (X["cell"] == c) & (X["region"] == -1)).sum()), float((ab & (X["cell"] == c) & (X["region"] == 1)).sum())
        if kind == "pooled":
            a_lo[c] = a_hi[c] = B[c] / (nl + nh)
        elif kind == "low":
            a_lo[c] = B[c] / nl
        elif kind == "high":
            a_hi[c] = B[c] / nh
        else:
            a_lo[c], a_hi[c] = 0.5 * B[c] / nl, 0.5 * B[c] / nh
    DD = {k: X[k] for k in KEYS}
    if kind != "pooled":
        ss = {"m": ss_window["m"], "cell": ss_window["cell"], "region": np.zeros(ss_window["m"].size, dtype=np.int64)}
        DD["dphi"] = X["dphi"] * R.quantile_targets(X, ss) / X["m"]
    DD["w"] = np.where(X["region"] == 0, 1.0, np.where(X["region"] == -1, -a_lo[X["cell"]], -a_hi[X["cell"]]))
    return DD, a_lo, a_hi


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    files, M, b, D0, sig = V4.setup()
    del D0
    with open(os.path.join(os.path.dirname(HERE), "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["J"]
    with open(os.path.join(os.path.dirname(HERE), "2026-11-29_background_layer", "b_for_weights.json"), encoding="utf-8") as f:
        bfw = json.load(f)["cells"]["J"]
    OS, SS = A.load_regions_with_mass("dimuon_pairs_v1"), A.load_regions_with_mass("dimuon_pairs_ss_v1")
    ab = W1.above(OS)
    B, k_cell, B_probe, sB = {}, np.zeros(20), {}, {}
    for c in J_CELLS:
        B[c] = float(bfw[str(c)]["B"])
        sB[c] = float(bfw[str(c)]["sB"])
        n_ss_c = float(((SS["region"] == 0) & (SS["cell"] == c)).sum())
        k_cell[c] = B[c] / max(n_ss_c, 1.0)
        B_probe[c] = sst[str(c)]["share_k_linear"] * float((ab & (OS["cell"] == c) & (OS["region"] == 0)).sum())
    print("B from b_for_weights.json; the probe template B for comparison:")
    for c in J_CELLS:
        print(" %3d | layer %9.1f +- %6.1f | probe %9.1f | difference %+.2f%% of probe" % (c, B[c], sB[c], B_probe[c], 100.0 * (B[c] / B_probe[c] - 1.0)))
    sw = SS["region"] == 0
    ss_window = {"cell": SS["cell"][sw], "m": SS["m"][sw]}
    win = OS["region"] == 0
    D_ss = {k: np.concatenate([OS[k][win], SS[k][sw]]) for k in KEYS}
    D_ss["w"] = np.concatenate([np.ones(int(win.sum())), -k_cell[SS["cell"][sw]]])
    names = {"main": "main", "fourth version (pooled, angle as it is)": "pooled", "low sideband only, angle scaled": "low", "high sideband only, angle scaled": "high"}
    sets, chains, res = {}, {}, {"line": SB.LINE, "B_per_cell": {str(c): B[c] for c in J_CELLS}}
    print("cell | background of the window | a_low | a_high")
    for name in list(names) + ["same-sign shape"]:
        if name == "same-sign shape":
            DD = D_ss
        else:
            DD, a_lo, a_hi = data_set(OS, ss_window, B, names[name])
        if name == "main":
            res["a_low"], res["a_high"] = {str(c): float(a_lo[c]) for c in J_CELLS}, {str(c): float(a_hi[c]) for c in J_CELLS}
            for c in J_CELLS:
                print(" %3d | %8.0f | %.4f | %.4f" % (c, B[c], a_lo[c], a_hi[c]))
            main_factors = (a_lo.copy(), a_hi.copy())
        c = V4.chain4(DD, M, b, Y7, True)
        chains[name], sets[name] = c, c["w"]
        r = c["r"]
        res[name] = {"signal": float(DD["w"][W1.above(DD)].sum()), "index_at_30": [float(v) for v in r["par"][:, 1]], "chi2": float(r["chi2"]), "ndf": int(r["bins"] - r["parameters"]),
                     "fit_passes": int(r["iterations"]), "rounds": c["rounds"], "last_move": c["move"]}
        print("%-42s signal %.0f ; chi2 %.0f / %d ; index at 30: %s ; fit %d passes ; tables: %d rounds, last move %.1e" % (
            name, res[name]["signal"], r["chi2"], r["bins"] - r["parameters"], " ".join("%.2f" % v for v in r["par"][:, 1]), r["iterations"], c["rounds"], c["move"]), flush=True)
        if names.get(name) == "pooled":
            rec = np.load(os.path.join(os.path.dirname(HERE), "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v4.npz"))
            res["fourth_version_against_its_recipe"] = float(np.max(np.abs(c["w"][:V4.N_FIRST] - rec["check_weights_first_rows"])))
            print("   against jpsi_weight_recipe_v4.npz: largest difference of the first rows' weights %.1e" % res["fourth_version_against_its_recipe"])
    keep = np.flatnonzero(W1.above(M))[:W2.N_USE]
    GG.setup()
    ks = V3.kernel_stats(M, keep, sets, [74210901])
    res["cells"], res["worst_in_errors"] = V4.table(ks, {k: v for k, v in sets.items() if k != "main"}, lambda nme: "main", ks["main"], sig, "cross-check minus main")
    d_lh = {}
    lo, hi = "low sideband only, angle scaled", "high sideband only, angle scaled"
    for i, c in enumerate(CELLS):
        if ks["main"]["weight"][i] > 0 and sig.get(c, 0) > 100:
            e_mean, e_var = np.sqrt(ks["main"]["var"][i] / sig[c]), np.sqrt((ks["main"]["m4c"][i] - ks["main"]["var"][i] ** 2) / sig[c])
            d_lh[str(c)] = [float((ks[lo]["mean"][i] - ks[hi]["mean"][i]) / e_mean), float((ks[lo]["var"][i] - ks[hi]["var"][i]) / e_var)]
    res["low_minus_high"] = d_lh
    print(" low only minus high only (mean, variance): " + " ; ".join("%s: %+.2f %+.2f" % (c, *v) for c, v in d_lh.items()))
    c = chains["main"]
    r, F, H = c["r"], V4.F, V4.H
    np.savez(os.path.join(HERE, "jpsi_weight_recipe_v5_layerb.npz"), par=r["par"], e1=r["e1"], e2=r["e2"], y_edges=Y7, y_nodes=c["yc"], x_low=H.XL, T1=c["t1"], T2=c["t2"],
             T1_edges_mu_lo=np.asarray(F.S3[0][1], dtype=np.float64), T1_edges_mu_hi=np.asarray(F.S3[1][1], dtype=np.float64), T1_edges_absy=np.asarray(F.S3[2][1], dtype=np.float64),
             T2_edges_dphi=W2.E_D, T2_edges_abs_eta_hi=W2.E_H, base_power=4.0, base_pt=30.0, steps=np.array([8.0, 13.0]), cells=np.array(J_CELLS),
             B_per_cell=np.array([B[x] for x in J_CELLS]), a_low=np.array([main_factors[0][x] for x in J_CELLS]), a_high=np.array([main_factors[1][x] for x in J_CELLS]),
             check_weights_first_rows=c["w"][:V4.N_FIRST])
    res["seconds"] = float(time.time() - t0)
    with open(os.path.join(HERE, "jpsi_weights_v5_layerb.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
