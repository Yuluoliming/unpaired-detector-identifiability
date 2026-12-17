# -*- coding: utf-8 -*-
"""Closed world for the pass weight: at which pT must the measured map be applied to the model? (probe; GPU)

Label: probe, sandbox; my check (Fable).  Sandbox seeds; numbers not to be quoted.

Why.  ds_apply.py: step two with the model weighted by the map eps moves L by about one posterior error depending on
whether eps is evaluated at the muons' generated pT (main run) or at the pT after the kernel (control "smeared").  The
choice was made by an argument (the loss of a global track depends on the trajectories in the muon chambers, not on
the measurement error of the momentum).  An argument is not a check.  This script builds a world in which the answer
is known and puts the whole procedure through it.

The world.  The model's J/psi pairs (the pool of the fit; generated kinematics x_true, bare-kernel response r, so the
measured pT is pT_true / (1 + r), directions unchanged, measured mass m).  A pair is lost with probability
1 - p(x_true), p = the map of ds_pass.py taken as the truth of this world: realistic steepness, and it depends on the
trajectories only.  Then exactly what was done to the data:
    pseudo-data  818,000 pairs drawn from the even half of the pool with probability proportional to the weight,
                 inside the peak core by the MEASURED mass; label = kept or lost; inputs = MEASURED kinematics.
    map'         ds_pass.fit_map on them (same candidates, same choice by validation; every fifth pair validates).
On the odd half of the pool, four weightings of the same pairs:
    T   w x p(x_true)        what the world's kept pairs are, on average (the target)
    A   w x map'(x_true)     the measured map applied at the generated pT       (ds_apply.py: main)
    B   w x map'(x_meas)     the measured map applied at the pT after the kernel (ds_apply.py: "smeared")
    0   w                    no weight
Statistic: per class of the J/psi group rows (both muons in the same phi bin; mu- one bin above; mu- one bin below),
the weighted mean and variance of the measured mass inside the group's window (2 sigma68, nd_windows.npz, hard
edges).  Errors of the differences to T: jackknife over 20 parts of the odd half (the pairs are the same in all four).

Known answer and predictions (written before the run; probability):
  KT1 (known answer)  A reproduces T: |mean_A - mean_T| below 0.02 MeV in each of the three classes, and the variance
       within 0.3% of T's.
  PT1 (0.70)  B does not: in the class "mu- one bin below" (pairs bending towards each other) mean_B - mean_T is
       negative, between -0.15 and -0.02 MeV, and at least three times A's difference in absolute value.
  PT2 (0.50)  no weight: in the class "mu- one bin below" mean_0 - mean_T is negative, between -0.20 and -0.02 MeV;
       in "mu- one bin above" its absolute value is below 0.02 MeV.
  PT3 (0.60)  the measured map against the truth on the odd half's core: mean |map'(x_true) - p(x_true)| below 0.015.

Changed after the smoke run (DS_SMOKE=1; its numbers are not used).  The first version pooled all pairs of a class
before taking the mean and the variance.  The classes mix group rows whose resolution differs by a factor two
(sigma68 24 to 54 MeV), and the loss is larger in the endcaps, so the pooled variance mostly measured how the mix of
group rows changes; the fit never sees that (each group row has its own statistic).  Now the mean and the variance
are taken per group row (eta+ bin, eta- bin, signed delta-phi bin; at least 5,000 pairs of the odd half in the
window), and a class reports the average over its group rows of (mean - mean_T) and of (variance / variance_T - 1),
weighted by the kept weight of T.  The known answer and the predictions stand as first written.

Added after the first formal run (seed 20261701; ds_toy.json and log_toy.txt are kept as they came out and are the
judged record of KT1 and PT1 to PT3).  That run: A reproduces T; B misses by about the whole effect of the weight.
Why B misses was a guess: the exact conditional probability given the measured kinematics would reproduce T for
any function of the measured kinematics (tower property), so B can only fail if the fitted map is wrong in the one
direction along which the measured mass varies at a fixed configuration (both 1/pT scaled together), where the
training sample is 2% thick and kept-or-lost correlates with the measured mass at the 0.01 level.  Three more
weightings test this and measure what the main reading owes to the map's values off the mass shell.  "Projected":
both pT multiplied by M0 / m, which puts the pair on the mass shell and leaves D, the etas and pT+/pT- unchanged.
    Bs  w x map'(x_meas projected with the measured mass)    the measured map without the mass direction
    As  w x map'(x_true projected with the generated mass)   only the pairs that radiated change
    Ts  w x p(x_true projected with the generated mass)      the truth without its values off the shell; Ts - T is
                                                             what ds_apply.py's main reading owes to those values
Second run: DS_TOY_RUN=b, seed 20261702, ds_toy_b.json.  Written before it (probability):
  KT1 again, same lines.
  PT4 (0.60)  Bs is close to T where B was not: |mean_Bs - mean_T| below 0.05 MeV in "mu- one bin below".
  PT5 (0.50)  |mean_Ts - mean_T| below 0.03 MeV in each of the three classes.
  PT6 (0.70)  B misses again: mean_B - mean_T in "mu- one bin below" between -0.25 and -0.10 MeV.
usage: python -B ds_toy.py -> ds_toy.json   (DS_SMOKE=1: 3 epochs, one candidate, own seed and file;
       DS_TOY_RUN=b: the second run with the three extra weightings judged)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
STEP2 = os.path.join(PROBES, "2026-12-03_network_step2_data")
sys.path.insert(0, STEP2)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("ND_STAGE", "none")
import nd_step2 as ND  # noqa: E402
import ds_pass as P  # noqa: E402
import ds_apply as AP  # noqa: E402

SMOKE = P.SMOKE
RUN = os.environ.get("DS_TOY_RUN", "")
SEED = 880201 if SMOKE else {"": 20261701, "b": 20261702}[RUN]
KEYS = ("A", "B", "0", "As", "Bs", "Ts")
N_DRAW = 818_000
M0, CORE = 3.0969, 0.060
NE, NP = 8, 12
NJK = 20
CLASSES = (("same_phi_bin", 0), ("mu_minus_one_bin_above", 1), ("mu_minus_one_bin_below", NP - 1))


def moments(x, w, gidx, part, G):
    """Per group: weighted sum, mean and variance of x, in total and with each jackknife part left out: [G, 1 + NJK]."""
    idx = gidx * NJK + part
    f = lambda v: np.bincount(idx, weights=v, minlength=G * NJK).reshape(G, NJK)
    loo = lambda s: np.concatenate([s.sum(axis=1, keepdims=True), s.sum(axis=1, keepdims=True) - s], axis=1)
    S0, S1, S2 = loo(f(w)), loo(f(w * x)), loo(f(w * x * x))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = S1 / S0
        return S0, mean, S2 / S0 - mean * mean


def jk(a):
    """Value and jackknife error of a quantity given as [total, leave-one-out ...]."""
    return float(a[0]), float(math.sqrt((NJK - 1) / NJK * np.sum((a[1:] - a[1:].mean()) ** 2)))


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    cache = ND.NJ.RES["J"]["cache"]
    net, sc = P.load_net(os.path.join(HERE, "ds_pass_net.pt"))
    chain = ND.S2.Chain2(cache)
    w = chain.w.cpu().numpy()
    mb = AP.bare_mass(chain)
    del chain
    torch.cuda.empty_cache()
    k = AP.model_kinematics(cache)
    z = np.load(cache)
    row = np.asarray(z["row"]).astype(np.int64)
    iep, jp, ien, jn = np.unravel_index(row, (NE, NP, NE, NP))
    dph = (jn - jp) % NP
    hw = np.load(os.path.join(STEP2, "nd_windows.npz"))["hw_J"][1][(iep * NE + ien) * NP + dph]       # 2 sigma68, per pair; NaN: no window
    ptp_m, ptn_m = k["ptp"] / (1.0 + k["rp"]), k["ptn"] / (1.0 + k["rn"])
    p_true = AP.eps_net(net, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"])
    n = w.size
    idx = np.arange(n)
    even = idx % 2 == 0
    core = np.abs(mb - M0) < CORE
    rng = np.random.default_rng(SEED)
    # ---- the pseudo-data: unit-weight pairs of the even half, peak core by the measured mass, measured kinematics
    pool = np.flatnonzero(even & core)
    pw = w[pool] / w[pool].sum()
    draw = pool[rng.choice(pool.size, size=N_DRAW, replace=True, p=pw)]
    y = rng.random(N_DRAW) < p_true[draw]
    X = P.features(k["D"][draw], ptp_m[draw], ptn_m[draw], k["ep"][draw], k["en"][draw])
    val = np.arange(N_DRAW) % 5 == 0
    log("world: %d pairs in the pool, even half core %d ; pseudo-data %d pairs (training %d, validation %d), kept fraction %.4f (the data's training half: 0.8647)"
        % (n, pool.size, N_DRAW, (~val).sum(), val.sum(), y.mean()))
    net2, h = P.fit_map(X[~val], y[~val], X[val], y[val], SEED + 1, log, "toy")
    # ---- the odd half, four weightings
    odd = ~even
    win = odd & np.isfinite(hw) & (np.abs(mb - M0) < np.where(np.isfinite(hw), hw, 0.0))
    eA = AP.eps_net(net2, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"])
    eB = AP.eps_net(net2, sc, k["D"], ptp_m, ptn_m, k["ep"], k["en"])
    oc = odd & core
    cal = {"mean_abs_difference_at_true": float(np.average(np.abs(eA[oc] - p_true[oc]), weights=w[oc])), "mean_difference_at_true": float(np.average(eA[oc] - p_true[oc], weights=w[oc])),
           "rms_between_the_two_applications": float(np.sqrt(np.average((eB[oc] - eA[oc]) ** 2, weights=w[oc])))}
    log("map' against the truth, odd half core: mean |difference| %.4f, mean %+.4f ; rms between its two applications %.4f" % (cal["mean_abs_difference_at_true"], cal["mean_difference_at_true"], cal["rms_between_the_two_applications"]))
    lt, lm = M0 / k["m_gen"], M0 / mb                                           # onto the mass shell: with the generated, with the measured mass
    eAs = AP.eps_net(net2, sc, k["D"], k["ptp"] * lt, k["ptn"] * lt, k["ep"], k["en"])
    eBs = AP.eps_net(net2, sc, k["D"], ptp_m * lm, ptn_m * lm, k["ep"], k["en"])
    pTs = AP.eps_net(net, sc, k["D"], k["ptp"] * lt, k["ptn"] * lt, k["ep"], k["en"])
    rad = np.abs(k["m_gen"] - M0) > 1e-3                                        # pairs that radiated more than 1 MeV
    cal["radiating_share_of_the_odd_core"] = float(w[oc & rad].sum() / w[oc].sum())
    cal["rms_truth_on_and_off_the_shell_radiating"] = float(np.sqrt(np.average((pTs[oc & rad] - p_true[oc & rad]) ** 2, weights=w[oc & rad])))
    cal["rms_map_measured_against_projected"] = float(np.sqrt(np.average((eB[oc] - eBs[oc]) ** 2, weights=w[oc])))
    log("pairs that radiated more than 1 MeV: %.4f of the odd core ; truth on against off the shell for them, rms %.4f ; map' at the measured kinematics against its projection, rms %.4f"
        % (cal["radiating_share_of_the_odd_core"], cal["rms_truth_on_and_off_the_shell_radiating"], cal["rms_map_measured_against_projected"]))
    W = {"T": w * p_true, "A": w * eA, "B": w * eB, "0": w, "As": w * eAs, "Bs": w * eBs, "Ts": w * pTs}
    part = (idx // 2) % NJK
    out = {"label": "probe, sandbox; closed world", "smoke": SMOKE, "run": RUN, "seed": SEED, "pairs_drawn": N_DRAW, "kept_fraction": float(y.mean()), "training": h, "calibration": cal, "classes": {}}
    key = (iep * NE + ien) * NP + dph                                           # the group row of a pair
    NKEY = NE * NE * NP
    pos = (k["D"] > 0).astype(np.int64)
    sel_all = [("all_group_rows", win, key, NKEY)] + [(name, win & (dph == d), key, NKEY) for name, d in CLASSES]
    sel_all += [("same_phi_bin_D_negative", win & (dph == 0) & (pos == 0), key, NKEY), ("same_phi_bin_D_positive", win & (dph == 0) & (pos == 1), key, NKEY)]
    for name, sel, gkey, G in sel_all:
        x = 1e3 * (mb[sel] - M0)                                                # MeV
        gi, pt = gkey[sel], part[sel]
        mo = {kk: moments(x, ww[sel], gi, pt, G) for kk, ww in W.items()}
        use = np.bincount(gi, minlength=G) >= 5000                              # group rows with enough pairs of the odd half
        wt = mo["T"][0][use, 0:1]                                               # the kept weight of T, fixed
        avg = lambda a: (wt * a[use]).sum(axis=0) / wt.sum()
        c = {"pairs": int(sel.sum()), "group_rows": int(use.sum()), "kept_fraction_T": float(W["T"][sel].sum() / w[sel].sum())}
        for kk in KEYS:
            dm, de = jk(avg(mo[kk][1] - mo["T"][1]))
            rv, re = jk(avg(mo[kk][2] / mo["T"][2] - 1.0))
            c[kk] = {"mean_minus_T_MeV": dm, "error_MeV": de, "variance_over_T_minus_1": rv, "error": re}
        out["classes"][name] = c
        log("%-26s pairs %8d in %2d group rows, kept %.3f ; mean - T [MeV]: A %+.4f +- %.4f | B %+.4f +- %.4f | none %+.4f +- %.4f ; variance / T - 1: A %+.5f +- %.5f | B %+.5f +- %.5f | none %+.5f +- %.5f"
            % (name, c["pairs"], c["group_rows"], c["kept_fraction_T"], c["A"]["mean_minus_T_MeV"], c["A"]["error_MeV"], c["B"]["mean_minus_T_MeV"], c["B"]["error_MeV"], c["0"]["mean_minus_T_MeV"], c["0"]["error_MeV"],
               c["A"]["variance_over_T_minus_1"], c["A"]["error"], c["B"]["variance_over_T_minus_1"], c["B"]["error"], c["0"]["variance_over_T_minus_1"], c["0"]["error"]))
        log("%-26s projected onto the shell ; mean - T [MeV]: Bs %+.4f +- %.4f | As %+.4f +- %.4f | Ts %+.4f +- %.4f ; variance / T - 1: Bs %+.5f +- %.5f | As %+.5f +- %.5f | Ts %+.5f +- %.5f"
            % ("", c["Bs"]["mean_minus_T_MeV"], c["Bs"]["error_MeV"], c["As"]["mean_minus_T_MeV"], c["As"]["error_MeV"], c["Ts"]["mean_minus_T_MeV"], c["Ts"]["error_MeV"],
               c["Bs"]["variance_over_T_minus_1"], c["Bs"]["error"], c["As"]["variance_over_T_minus_1"], c["As"]["error"], c["Ts"]["variance_over_T_minus_1"], c["Ts"]["error"]))
    C = out["classes"]
    three = [C[nm] for nm, _ in CLASSES]
    below, above = C["mu_minus_one_bin_below"], C["mu_minus_one_bin_above"]
    kt1 = max(abs(c["A"]["mean_minus_T_MeV"]) for c in three) < 0.02 and max(abs(c["A"]["variance_over_T_minus_1"]) for c in three) < 0.003
    out["KT1"] = {"largest_mean_difference_MeV": max(abs(c["A"]["mean_minus_T_MeV"]) for c in three), "largest_variance_difference": max(abs(c["A"]["variance_over_T_minus_1"]) for c in three), "pass": bool(kt1)}
    b, a, zr = below["B"]["mean_minus_T_MeV"], below["A"]["mean_minus_T_MeV"], below["0"]["mean_minus_T_MeV"]
    out["tests"] = {"PT1": {"B_minus_T_MeV": b, "A_minus_T_MeV": a, "hit": bool(-0.15 <= b <= -0.02 and abs(b) >= 3.0 * abs(a))},
                    "PT2": {"none_minus_T_below_MeV": zr, "none_minus_T_above_MeV": above["0"]["mean_minus_T_MeV"], "hit": bool(-0.20 <= zr <= -0.02 and abs(above["0"]["mean_minus_T_MeV"]) < 0.02)},
                    "PT3": {"mean_abs_difference": cal["mean_abs_difference_at_true"], "hit": bool(cal["mean_abs_difference_at_true"] < 0.015)}}
    bs = below["Bs"]["mean_minus_T_MeV"]
    ts = [c["Ts"]["mean_minus_T_MeV"] for c in three]
    out["tests_of_the_second_run"] = {"PT4": {"Bs_minus_T_below_MeV": bs, "hit": bool(abs(bs) < 0.05)},
                                      "PT5": {"Ts_minus_T_MeV_three_classes": ts, "hit": bool(max(abs(t) for t in ts) < 0.03)},
                                      "PT6": {"B_minus_T_below_MeV": b, "hit": bool(-0.25 <= b <= -0.10)}}
    log("KT1: A reproduces T: largest mean difference %.4f MeV, largest variance difference %.5f -> %s" % (out["KT1"]["largest_mean_difference_MeV"], out["KT1"]["largest_variance_difference"], kt1))
    log("predictions: " + json.dumps(out["tests"]))
    log("predictions of the second run: " + json.dumps(out["tests_of_the_second_run"]))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "ds_toy%s.json" % ("_smoke" if SMOKE else ("_" + RUN if RUN else ""))), "w", encoding="utf-8"), indent=1)
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
