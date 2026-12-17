# -*- coding: utf-8 -*-
"""The correlation length of the smoothness prior, chosen once more on the final mass-row configuration (probe; GPU).

Label: probe; my check (Fable), no second implementation.  Data readings are not results.
Decision (Ziqing 2026-12-10, item 6: "(a) 最终配置上重选"; the rule itself is of 2026-12-03: eight folds against two,
rotated five times; the held-out data rows are compared only with model pairs the training did not use).

What "the final configuration" is here.  The mass rows of gt_run.py "main_n2.0": Z under the rule "both muons have a
global track" with the pass weight and the same-sign factor 1.75, J/psi "moved, dropped" with its pass map, the
direction term, the scale's own prior, window m0 +- 2 sigma68, two passes, the solver of sb_solve.py.
    NOT in: the charge rows (decision of 2026-12-10, item 7: they enter the main configuration).  Their data values may
    not be read before the reading table is frozen, and the length has to be fixed before the freeze.
    reason they can be left out   the charge rows are 116 means over phi; they carry the level of O per eta bin, which
            the mass rows cannot see, and nothing about the structure the smoothness prior acts on.
    check   cl_charge.py (closed world): the held-out chi2 curve with and without the charge rows in the training.
What is varied.  ell in S2.prior(ell): the smoothness of E and O in phi and eta and the eta steps of the scale, K, L.
Procedure, per rotation (held-out folds h, the other eight for training) and per ell:
    training   model pairs with even index (their weights; the odd ones set to zero), data of the eight folds; the data
               procedure in full: pass 1 from zero with the rows of the kernel's own random part, pass 2 from zero
               with the rows at the pass-1 solution.
    rows       the blocks are built with ALL model pairs and ALL folds, so the valid phi rows and the used groups are
               those of the final configuration at that pass's rows; then the weights are switched to the half and
               the model's share of the row variance is recomputed.  Thresholds inside BlockD.data are lowered to 40
               pairs for the fold subsets and the result is masked to the used groups of the final configuration.
    data rows of a subset of folds: phi rows: mean of the subset, variance = (variance of all folds) x (pairs of all
               folds) / (pairs of the subset), as on 2026-12-03 (nj_joint.Block.data); group rows: BlockD.tstat on
               the subset's own sums (background subtraction included).
    score      the held-out folds' rows against the model pairs with odd index, at the pass-2 solution and rows:
               chi2 of the six row classes; the phi rows keep their free offset per group (fitted on the held-out
               rows); the background dilution of the phi rows is the one of the training folds.
Rule (written before the run).  The length with the smallest sum, over the five rotations, of the held-out chi2 of
    the six row classes.  Grid: 0.5 / sqrt(2)^k, k = 0..4 (0.5, 0.354, 0.25, 0.177, 0.125).  If the smallest sum is at
    an end of the grid, the grid is extended by one step on that side (CL_ELLS) until it is not.
Limits.  Training sees half of the model pairs (twice the model's noise of the final configuration) and eight tenths
    of the data.

Known answers (written 2026-12-10 before any run)
  KL1  all ten folds, all model pairs, ell = 0.25, through this script's handling of the blocks: the 48 estimates
       equal main_n2.0 of sb_run<TAG>.json within 1e-6 posterior errors.
  KL2  the two halves of the model hold 50 +- 0.5 percent of the sum of weights of each chain; every held-out pair of
       folds holds 20 +- 0.3 percent of the data's pairs of each resonance (frozen window).
Predictions (written 2026-12-10 before the full run; probabilities)
  PL1 (0.65)  the smallest sum is at 0.25 or at 0.177.
  PL2 (0.45)  it is at 0.25: the configuration does not change.
  PL3 (0.60)  at the chosen length the held-out chi2 per degree of freedom of the Z phi rows is between 1.00 and 1.05
              (2026-12-03, version one: 1.028).
  PL4 (0.60)  the J/psi group-variance rows have the largest held-out chi2 per row of the six classes at every
              length, and that chi2 changes by less than 10 percent over the grid.
  PL5 (0.50)  the Z phi rows alone choose a length one step shorter than the sum does.

usage: [NC_SMOKE=1] [CL_ELLS=0.5,0.353553,...] [CL_ROT=5] [CL_SKIP_KL1=1] [CL_CPU=1] python -B cl_select.py   -> cl_select<_smoke>.json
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
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
SBD = os.path.join(PROBES, "2026-12-10_solver_bookkeeping")
if os.environ.get("CL_CPU") == "1":                       # wiring checks on the CPU while the GPU is busy (the trick of qc_block.py)
    _dev = torch.device
    torch.device = lambda *a, **k: _dev("cpu") if (a and a[0] == "cuda") else _dev(*a, **k)
sys.path.insert(0, GT)
sys.path.insert(0, SBD)
import gt_run as GR  # noqa: E402
import sb_solve as SB  # noqa: E402

M, FF, ND, SP, G = GR.M, GR.FF, GR.ND, GR.SP, GR.G
S2, C, DA = ND.S2, ND.C, FF.DA
T64, SMOKE, TAG, ITERS = GR.T64, GR.SMOKE, GR.TAG, GR.ITERS
WI, KSS, FLOOR = 2, GR.KSS_RULE, 40.0
VARS = {"Z": "_glob", "J": "_rule"}
CLASSES = ("Z phi rows", "Z group means", "Z group variances", "J/psi phi rows", "J/psi group means", "J/psi group variances")
GRID = [0.5 / math.sqrt(2.0) ** k for k in range(5)]
ELLS = [float(v) for v in os.environ["CL_ELLS"].split(",")] if os.environ.get("CL_ELLS") else (GRID[2:4] if SMOKE else GRID)
ROT = [(8, 9), (0, 1), (2, 3), (4, 5), (6, 7)][:int(os.environ.get("CL_ROT", "1" if SMOKE else "5"))]
key = lambda e: "%.6g" % e


def model_share(B):
    """The model's share of the phi rows' variance at the layer, with the chain's current weights (BlockD.__init__'s formula)."""
    R = B.sums("layer")[0]
    s0 = torch.clamp(R[0], min=1e-30)
    mean = R[1] / s0
    return ((R[4] - 2.0 * mean * R[3] + mean * mean * R[2]) / s0 ** 2)[B.tb]


def set_folds(B, z, folds):
    """The data side of a block from a subset of the ten folds (None: all ten, which reproduces the constructor)."""
    idx = list(range(z["os"].shape[0])) if folds is None else list(folds)
    s0f, _, var_f = C.data_rows(B.dfold.sum(axis=0)[B.bins])
    s0, mean, _ = C.data_rows(B.dfold[idx].sum(axis=0)[B.bins])
    with np.errstate(divide="ignore", invalid="ignore"):
        var = var_f * s0f / s0
    ok = (s0 >= 10) & np.isfinite(mean) & np.isfinite(var) & (var > 0)
    B.y_r, B.var_d = T64(np.where(ok, mean, 0.0)), T64(np.where(ok, var, np.inf))
    agg = lambda a: np.stack([np.bincount(B.g_np, weights=a[B.bins, k], minlength=B.G) for k in range(a.shape[1])], axis=1)
    B.d_os = np.stack([agg(z["os"][idx].sum(axis=0)[:, wi, :]) for wi in range(4)])
    B.d_ss = np.stack([agg(z["ss"][idx].sum(axis=0)[:, wi, :]) for wi in range(4)])
    B.d_band = agg(z["band"][idx].sum(axis=0))


def rows_of(B, z, folds, full_ok):
    """The data rows of a subset of folds for the solve or the score, the group rows masked to the final configuration's."""
    set_folds(B, z, folds)
    saved = ND.MIN_S0
    ND.MIN_S0 = saved if folds is None else FLOOR
    try:
        d = B.data(WI, kss=(KSS if B.res == "Z" else None))
    finally:
        ND.MIN_S0 = saved
    keep = full_ok & d["ok"]
    k = T64(keep.astype(np.float64))
    for name in ("y_mu", "w_mu", "y_v", "w_v"):
        d[name] = d[name] * k
    d["ok"] = keep
    return d


def dof_of(B, d):
    ok = d["w_r"] > 0
    return [int(ok.sum()) - int(torch.unique(B.grp[ok]).numel()), int(d["ok"].sum()), int(d["ok"].sum())]


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; the correlation length chosen on held-out rows of the final mass-row configuration; data readings are not results",
           "smoke": SMOKE, "ells": ELLS, "rotations": [list(r) for r in ROT], "window": ND.WNAME[WI], "same_sign_factor": KSS, "floor_pairs": FLOOR, "scan": {}}
    jpath = os.path.join(HERE, "cl_select%s.json" % TAG)
    if os.path.exists(jpath):
        out["scan"].update(json.load(open(jpath, encoding="utf-8")).get("scan", {}))
    dump = lambda: json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)

    maps = M.load_map()
    chain = {"Z": M.build_chain("Z", maps), "J": M.build_chain("J", maps)}
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chain["Z"].w = chain["Z"].w * T64(G.pair_pass(G.load_map(os.path.join(GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    wF = {r: chain[r].w.clone() for r in "ZJ"}
    even = {r: (torch.arange(chain[r].n, device=wF[r].device) % 2 == 0).to(wF[r].dtype) for r in "ZJ"}
    wA = {r: wF[r] * even[r] for r in "ZJ"}
    wB = {r: wF[r] * (1.0 - even[r]) for r in "ZJ"}
    Zd = {r: {n: np.load(os.path.join(ND.HERE, "nd_data_%s%s.npz" % (r, VARS[r])))[n] for n in ("os", "ss", "band")} for r in "ZJ"}
    SP.install("wide")
    SB.install(S2)
    T = out["tests"] = {}
    share_m = {r: float(wA[r].sum() / wF[r].sum()) for r in "ZJ"}
    share_d = {r: [float(Zd[r]["os"][list(h), :, 0, 0].sum() / Zd[r]["os"][:, :, 0, 0].sum()) for h in ROT] for r in "ZJ"}
    T["KL2"] = {"share_of_the_weights_in_the_training_half": share_m, "share_of_the_pairs_in_the_held_out_folds": share_d,
                "pass": bool(all(abs(v - 0.5) < 0.005 for v in share_m.values()) and all(abs(v - 0.2) < 0.003 for r in "ZJ" for v in share_d[r]))}
    log("KL2: training half of the weights %s ; held-out folds %s -> %s" % (share_m, {r: ["%.4f" % v for v in share_d[r]] for r in "ZJ"}, T["KL2"]["pass"]))

    def two_pass(ell, train, wtrain, keep_h=False):
        """The data procedure on the folds `train` (None: all) with the model weights wtrain.  -> x, blocks of pass 2, used groups, record."""
        for ch in chain.values():
            ch.mode = M.MAIN
            ch.set_split(True)
        x_rows, rec = None, {}
        for p in (1, 2):
            blocks, fulls = [], []
            for r in "ZJ":
                chain[r].w = wF[r]
                chain[r].point(x_rows)
                B = ND.BlockD(r, chain=chain[r], var=VARS[r])
                fulls.append(B.data(WI, kss=(KSS if r == "Z" else None))["ok"].copy())
                blocks.append(B)
            for r, B in zip("ZJ", blocks):
                chain[r].w = wtrain[r]
                B.var_m_ref = model_share(B)
            data = [rows_of(B, Zd[r], train, f) for r, B, f in zip("ZJ", blocks, fulls)]
            x, parts, pr, H, P, n = SB.solve(blocks, data, ell, iters=ITERS)
            s = SB.RECORDS.pop()
            rec["pass_%d" % p] = {"iterations": n, "stopped_on_the_stop_line": s["stopped_on_the_stop_line"], "chi2": parts, "prior_term": pr,
                                  "five_failed_before_the_last_iteration": bool(any(i["all_five_trials_failed"] for i in s["iterations"][:-1])),
                                  "five_failed_in_the_last_iteration": bool(s["iterations"][-1]["all_five_trials_failed"]),
                                  "full_step_at_the_end_point_in_posterior_errors": s["end_point"]["full_step_in_posterior_errors"],
                                  "rows": [[int(B.nrow), int(B.G), int(d["ok"].sum())] for B, d in zip(blocks, data)]}
            if p == 1:
                x_rows = x
                del H, P, blocks, data
                torch.cuda.empty_cache()
        if keep_h:
            rec["summary"] = ND.summ(x, H, P)
        del H, P, data
        torch.cuda.empty_cache()
        return x, blocks, fulls, rec

    # ---- KL1: the handling of the blocks reproduces the main configuration
    ref_path = os.path.join(SBD, "sb_run%s.json" % TAG)
    if os.path.exists(ref_path) and os.environ.get("CL_SKIP_KL1") != "1":
        x, blocks, fulls, rec = two_pass(S2.ELL, None, wF, keep_h=True)
        ref = json.load(open(ref_path, encoding="utf-8"))["runs"]["main_n2.0"]
        d = float(np.max(np.abs(np.array(rec["summary"]["est"])[:48] - np.array(ref["est"])[:48]) / np.array(ref["sd"])[:48]))
        T["KL1"] = {"largest_difference_in_posterior_errors": d, "iterations": [rec["pass_1"]["iterations"], rec["pass_2"]["iterations"]],
                    "iterations_of_the_reference": [len(ref["pass_1"]["solver"]["iterations"]), len(ref["solver"]["iterations"])], "pass": bool(d < 1e-6)}
        log("KL1: all folds, all pairs, ell %.3g against main_n2.0: largest difference %.2e posterior errors -> %s   (%.0f s)" % (S2.ELL, d, T["KL1"]["pass"], time.time() - t0))
        del x, blocks
        torch.cuda.empty_cache()
        dump()

    # ---- the scan
    for ell in ELLS:
        e = out["scan"].setdefault(key(ell), {"ell": ell, "rotations": {}})
        for h in ROT:
            hk = "%d,%d" % h
            if hk in e["rotations"]:
                continue
            tr = [f for f in range(10) if f not in h]
            x, blocks, fulls, rec = two_pass(ell, tr, wA)
            dil = [(B.fg.copy(), B.dil_r.clone()) for B in blocks]
            for r, B in zip("ZJ", blocks):
                chain[r].w = wB[r]
                B.var_m_ref = model_share(B)
            dsc = [rows_of(B, Zd[r], h, f) for r, B, f in zip("ZJ", blocks, fulls)]
            for B, (fg, dl) in zip(blocks, dil):
                B.fg, B.dil_r = fg, dl
            held = [B.chi2(B.stats(x), d) for B, d in zip(blocks, dsc)]
            dof = [dof_of(B, d) for B, d in zip(blocks, dsc)]
            rec.update({"held_out_chi2": held[0] + held[1], "held_out_dof": dof[0] + dof[1], "held_out_sum": float(sum(held[0]) + sum(held[1]))})
            e["rotations"][hk] = rec
            for r in "ZJ":
                chain[r].w = wF[r]
            del x, blocks, dsc, dil
            torch.cuda.empty_cache()
            log("  ell %-8.4g held out %s: chi2 %s (dof %s) sum %.1f ; training chi2 Z %s J/psi %s ; iterations %d + %d ; end-point step %.4f   (%.0f s)"
                % (ell, hk, " ".join("%.1f" % v for v in rec["held_out_chi2"]), " ".join("%d" % v for v in rec["held_out_dof"]), rec["held_out_sum"],
                   " ".join("%.1f" % v for v in rec["pass_2"]["chi2"][0]), " ".join("%.1f" % v for v in rec["pass_2"]["chi2"][1]),
                   rec["pass_1"]["iterations"], rec["pass_2"]["iterations"], rec["pass_2"]["full_step_at_the_end_point_in_posterior_errors"], time.time() - t0))
            dump()
        if len(e["rotations"]) == len(ROT):
            a = np.array([e["rotations"]["%d,%d" % h]["held_out_chi2"] for h in ROT])
            n = np.array([e["rotations"]["%d,%d" % h]["held_out_dof"] for h in ROT])
            e["by_class"], e["dof_by_class"], e["sum"] = [float(v) for v in a.sum(axis=0)], [int(v) for v in n.sum(axis=0)], float(a.sum())
            log("ell %-8.4g summed over %d rotations: %s = %.1f" % (ell, len(ROT), " + ".join("%.1f" % v for v in e["by_class"]), e["sum"]))
            dump()

    done = {k_: v for k_, v in out["scan"].items() if "sum" in v}
    if done:
        order = sorted(done, key=lambda k_: -done[k_]["ell"])
        best = min(done, key=lambda k_: done[k_]["sum"])
        by_class = {c: min(done, key=lambda k_: done[k_]["by_class"][i]) for i, c in enumerate(CLASSES)}
        out["choice"] = {"ell": done[best]["ell"], "sum": done[best]["sum"], "at_an_end_of_the_grid": bool(best in (order[0], order[-1])),
                         "sums": {k_: done[k_]["sum"] for k_ in order}, "choice_by_class": {c: done[v]["ell"] for c, v in by_class.items()}}
        log("smallest held-out sum at ell %.4g%s ; by class: %s" % (done[best]["ell"], " (AT AN END OF THE GRID)" if out["choice"]["at_an_end_of_the_grid"] else "",
                                                                    {c: "%.4g" % v for c, v in out["choice"]["choice_by_class"].items()}))
        if not SMOKE and len(ROT) == 5 and all(key(v) in done for v in GRID):
            P_ = out["predictions"] = {}
            ell_b = done[best]["ell"]
            near = lambda a, b: abs(a - b) < 1e-4
            P_["PL1"] = {"ell": ell_b, "hit": bool(near(ell_b, GRID[2]) or near(ell_b, GRID[3]))}
            P_["PL2"] = {"ell": ell_b, "hit": bool(near(ell_b, GRID[2]))}
            per = done[best]["by_class"][0] / done[best]["dof_by_class"][0]
            P_["PL3"] = {"chi2_per_dof_Z_phi_rows": per, "hit": bool(1.00 <= per <= 1.05)}
            rows = {k_: [done[k_]["by_class"][i] / max(done[k_]["dof_by_class"][i], 1) for i in range(6)] for k_ in order}
            jv = [done[k_]["by_class"][5] for k_ in order]
            P_["PL4"] = {"chi2_per_row_by_class": rows, "J_group_variance_chi2": jv,
                         "hit": bool(all(int(np.argmax(rows[k_])) == 5 for k_ in order) and (max(jv) - min(jv)) / min(jv) < 0.10)}
            ez = out["choice"]["choice_by_class"]["Z phi rows"]
            P_["PL5"] = {"choice_by_the_Z_phi_rows": ez, "choice_by_the_sum": ell_b, "hit": bool(near(ez, ell_b / math.sqrt(2.0)))}
            log("predictions: " + json.dumps(P_))
    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps(T))
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
