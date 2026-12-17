# -*- coding: utf-8 -*-
"""Choosing the smoothness strength when the model has sampling noise of its own (probe, sandbox; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

What was seen (nc_run.py's data stage, 2026-12-03): on the data the held-out chi2 keeps falling as the smoothness
prior is relaxed (ELL 0.5 -> 0.0625: 2,030 -> 1,842 -> 1,763 -> 1,709) and has no minimum inside the scan, while in
world M it turns at 0.125.  A candidate reason that has nothing to do with the detector: the held-out DATA rows are
compared with the SAME MODEL PAIRS the fields were trained against.  The model's rows carry sampling noise of their
own (the chain keeps a tenth of the pool; var_m is larger than var_d); the fields can fit that noise; the held-out
rows contain the very same noise; so the held-out chi2 rewards fitting it.  World M did not show this because its
pseudo-data are made from the model's own pairs: the model's noise cancels there by construction.

Remedy tested here: score the held-out rows against model pairs that were NOT used in training.

Stages (NC_GN): Gauss-Newton on the fine grid (nc_gn.py), every pair of the pool (z_chain_s1.npz).
  worldm  A closed world with the data analysis's structure, the pool's pairs in four disjoint quarters (index mod 4):
            quarter 0  pseudo-data to train on   (the simulated map as O; its own sampling noise is the "data" noise)
            quarter 1  pseudo-data held out      (the same)
            quarter 2  the model the fields are trained against (no map)
            quarter 3  the model the held-out rows are scored against (no map)
          Per ELL: the honest score (quarter 1 against quarter 3), the shared score (quarter 1 against quarter 2,
          the model of the training), and the truth's verdict (O against the simulated map, fine grid).
  data    The data's folds rotated 8:2 (five rotations).  The model in two halves: even pairs train, odd pairs score.
          Per ELL: honest and shared scores summed over the rotations.  Then every pair and all the data at the ELL
          the honest score chooses: fields, tiers, first harmonics next to the binned map's.

Written before the run (2026-12-03; probability):
  H1 (0.6)  world M: the shared score is smallest at an ELL at least two grid steps (a factor 2) below the honest
            score's.
  H2 (0.6)  world M: the honest score chooses within one grid step of the ELL with the best fine-grid correlation.
  H3 (0.5)  data: the honest score has its minimum inside the grid, at ELL 0.0625 or above; the shared score's
            minimum is at a smaller ELL.
  H4 (0.5)  data, every pair, the honest ELL: the cos amplitude of the bin-averaged O in each eta bin has the binned
            map's sign in all eight bins and is within 1e-3 of it in the six bins with |eta| < 1.8.
usage: NC_GN=worldm|data python -B nc_gn_honest.py   (NC_SMOKE=1: the two-file pool, wiring only)
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NC_STAGE", "ka")
import nc_gn as GN  # noqa: E402

R, C, T, DEV, NG, F64, NEg, NPg = GN.R, GN.C, GN.T, GN.DEV, GN.NG, GN.F64, GN.NEg, GN.NPg
STAGE = os.environ.get("NC_GN", "worldm")
CACHE = R.CACHE if R.SMOKE else GN.CACHE_FULL
TAG = "_smoke" if R.SMOKE else ""
ELLS = tuple(0.5 / np.sqrt(2.0) ** k for k in range(11))
if R.SMOKE:
    ELLS = ELLS[2:5]


def rows_of_chain(ch, S, truth):
    """Row means of another set of pairs on S's rows: (mean, variance of the mean, usable)."""
    with torch.no_grad():
        s0, mean, var, w2 = ch.sums(ch.mass_truth() if truth else ch.mass())
        neff = s0 ** 2 / torch.clamp(w2, min=1e-300)
    return mean[S.tb], var[S.tb], (neff[S.tb] >= 100)


def chi2_of(G, pred, y, w):
    return float(torch.sum(G.white(y - pred, w) ** 2))


def dof_of(S, w):
    ok = w > 0
    return int(ok.sum()) - int(torch.unique(S.grp[ok]).numel())


def pick(scores):
    return float(min(scores, key=lambda e: scores[e]))


def stage_worldm():
    t0 = time.time()
    # (smoke: the two-file pool has no usable row in a quarter; halves that overlap are used, wiring only)
    st, o0, o1, o2, o3 = (2, 0, 1, 0, 1) if R.SMOKE else (4, 0, 1, 2, 3)
    S2, S3 = R.Setup(CACHE, st, o2), R.Setup(CACHE, st, o3)
    G2, G3 = GN.Grid(S2), GN.Grid(S3)
    cmap = S2.ch.cmap.cpu().numpy()
    q0, q1 = C.Chain(CACHE, pair_stride=st, pair_offset=o0), C.Chain(CACHE, pair_stride=st, pair_offset=o1)
    yA, vA, okA = rows_of_chain(q0, S2, True)                    # train: quarter 0 on the rows of quarter 2
    yB3, vB3, okB3 = rows_of_chain(q1, S3, True)                 # held out, honest: quarter 1 on the rows of quarter 3
    yB2, vB2, okB2 = rows_of_chain(q1, S2, True)                 # held out, shared: quarter 1 on the rows of quarter 2
    del q0, q1
    torch.cuda.empty_cache()
    vm2, vm3 = torch.as_tensor(S2.var_m, device=DEV), torch.as_tensor(S3.var_m, device=DEV)
    wA = torch.where(okA, 1.0 / (vA + vm2), torch.zeros_like(vA))
    wB3 = torch.where(okB3, 1.0 / (vB3 + vm3), torch.zeros_like(vB3))
    wB2 = torch.where(okB2, 1.0 / (vB2 + vm2), torch.zeros_like(vB2))
    zero = torch.zeros(2 * NG, dtype=F64, device=DEV)
    out = {"label": "probe, sandbox; closed world", "pairs_per_quarter": S2.ch.n, "rows_train": int(okA.sum()), "dof_train": dof_of(S2, wA),
           "dof_honest": dof_of(S3, wB3), "dof_shared": dof_of(S2, wB2),
           "null": {"honest": chi2_of(G3, G3.rows(zero), yB3, wB3), "shared": chi2_of(G2, G2.rows(zero), yB2, wB2)}, "ells": {}}
    print("pairs per quarter %d ; train rows %d (dof %d) ; held-out dof: honest %d, shared %d ; held-out chi2 with no fields: honest %.1f, shared %.1f"
          % (S2.ch.n, out["rows_train"], out["dof_train"], out["dof_honest"], out["dof_shared"], out["null"]["honest"], out["null"]["shared"]), flush=True)
    prev = None
    for e in ELLS:
        x, chi, pr, H, nit = G2.solve(yA, wA, e, x0=prev)
        prev = x
        del H
        O = x[NG:].reshape(NEg, NPg).cpu().numpy()
        E = x[:NG].reshape(NEg, NPg).cpu().numpy()
        rec = {"train": chi, "honest": chi2_of(G3, G3.rows(x), yB3, wB3), "shared": chi2_of(G2, G2.rows(x), yB2, wB2), "iterations": nit,
               "corr_fine": T.corr(O, cmap)[0], "corr_binned": T.corr(T.binned_of(O), T.binned_of(cmap))[0], "E_over_O": R.e_over_o(E, O)}
        out["ells"]["%.6g" % e] = rec
        print("  ELL %-8.4g train %.1f | held-out: honest %.1f, shared %.1f | O against the truth: fine %.3f, 8 x 12 %.4f | rms(E)/rms(O) %.3f   (%.0f s)"
              % (e, chi, rec["honest"], rec["shared"], rec["corr_fine"], rec["corr_binned"], rec["E_over_O"], time.time() - t0), flush=True)
    keys = list(out["ells"])
    b_h, b_s = pick({k: out["ells"][k]["honest"] for k in keys}), pick({k: out["ells"][k]["shared"] for k in keys})
    b_t = float(max(keys, key=lambda k: out["ells"][k]["corr_fine"]))
    steps = lambda a, b: abs(np.log2(a / b)) * 2.0
    out.update({"best_honest": b_h, "best_shared": b_s, "best_by_truth": b_t,
                "tests": {"H1": bool(b_s < b_h and steps(b_h, b_s) >= 2 - 1e-9), "H2": bool(steps(b_h, b_t) <= 1 + 1e-9)}})
    print("smallest held-out chi2: honest at ELL %.4g, shared at ELL %.4g ; best fine-grid correlation at ELL %.4g" % (b_h, b_s, b_t))
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nc_gn_honest_worldm%s.json" % TAG), "w", encoding="utf-8"), indent=1)


def data_part(S, folds):
    d = S.dfold
    s0f, mean_f, var_f = C.data_rows(d.sum(axis=0)[S.bins])
    s0, mean, _ = C.data_rows(d[list(folds)].sum(axis=0)[S.bins])
    with np.errstate(divide="ignore", invalid="ignore"):
        var = var_f * s0f / s0
    ok = (s0 >= 10) & np.isfinite(mean)
    return torch.as_tensor(np.where(ok, mean, 0.0), device=DEV), S.weights(np.where(ok, var, np.inf))


def stage_data():
    t0 = time.time()
    Se, So = R.Setup(CACHE, 2, 0), R.Setup(CACHE, 2, 1)
    Ge, Go = GN.Grid(Se), GN.Grid(So)
    rotations = [(8, 9), (0, 1), (2, 3), (4, 5), (6, 7)]
    if R.SMOKE:
        rotations = rotations[:2]
    parts = []
    for ho in rotations:
        tr = [f for f in range(10) if f not in ho]
        parts.append((data_part(Se, tr), data_part(So, ho), data_part(Se, ho)))
    zero = torch.zeros(2 * NG, dtype=F64, device=DEV)
    null_o, null_e = Go.rows(zero), Ge.rows(zero)
    out = {"label": "probe, sandbox; real data, not a result", "pairs_per_half": Se.ch.n, "rows_even": Se.nrow, "rows_odd": So.nrow,
           "var_m_over_var_d_median_half": float(np.median(Se.var_m / Se.var_d)),
           "null": {"honest": float(sum(chi2_of(Go, null_o, yB, wB) for (_, (yB, wB), _) in parts)), "shared": float(sum(chi2_of(Ge, null_e, yS, wS) for (_, _, (yS, wS)) in parts))},
           "dof": {"honest": int(sum(dof_of(So, wB) for (_, (yB, wB), _) in parts)), "shared": int(sum(dof_of(Se, wS) for (_, _, (yS, wS)) in parts))}, "ells": {}}
    print("pairs per half %d ; rows %d (even pairs), %d (odd pairs) ; var_m / var_d median %.2f ; held-out chi2 with no fields, summed over %d rotations: honest %.1f (dof %d), shared %.1f (dof %d)"
          % (Se.ch.n, Se.nrow, So.nrow, out["var_m_over_var_d_median_half"], len(rotations), out["null"]["honest"], out["dof"]["honest"], out["null"]["shared"], out["dof"]["shared"]), flush=True)
    prev = {}
    for e in ELLS:
        hs, ss, trs = [], [], []
        for k, ((yA, wA), (yB, wB), (yS, wS)) in enumerate(parts):
            x, chi, pr, H, nit = Ge.solve(yA, wA, e, x0=prev.get(k))
            prev[k] = x
            del H
            hs.append(chi2_of(Go, Go.rows(x), yB, wB))
            ss.append(chi2_of(Ge, Ge.rows(x), yS, wS))
            trs.append(chi)
        out["ells"]["%.6g" % e] = {"honest": hs, "shared": ss, "train": trs, "honest_sum": float(np.sum(hs)), "shared_sum": float(np.sum(ss))}
        print("  ELL %-8.4g held-out chi2, summed: honest %.1f, shared %.1f | per rotation, honest: %s   (%.0f s)"
              % (e, np.sum(hs), np.sum(ss), " ".join("%.1f" % v for v in hs), time.time() - t0), flush=True)
    keys = list(out["ells"])
    b_h, b_s = pick({k: out["ells"][k]["honest_sum"] for k in keys}), pick({k: out["ells"][k]["shared_sum"] for k in keys})
    out.update({"best_honest": b_h, "best_shared": b_s})
    print("smallest held-out chi2: honest at ELL %.4g, shared at ELL %.4g" % (b_h, b_s), flush=True)
    del Se, So, Ge, Go, parts, prev
    torch.cuda.empty_cache()

    # every pair, all the data, the honest ELL
    S = R.Setup(CACHE, 1)
    G = GN.Grid(S)
    s0f, mean_f, var_f = C.data_rows(S.dfold.sum(axis=0)[S.bins])
    y, w = torch.as_tensor(mean_f, device=DEV), S.weights(var_f)
    chi_null = chi2_of(G, G.rows(zero), y, w)
    x, chi, pr, H, nit = G.solve(y, w, b_h)
    E, O = x[:NG].reshape(NEg, NPg).cpu().numpy(), x[NG:].reshape(NEg, NPg).cpu().numpy()
    tiers, keep = GN.tiers_of(H, G.prior(b_h))
    ma = json.load(open(os.path.join(R.PROBES, "2026-12-03_phi_map", "map_analysis.json"), encoding="utf-8"))
    ref = ma["against_model_without_map"]["odd_harmonics"]
    c_ref, s_ref = np.array([r["cos1"] for r in ref]), np.array([r["sin1"] for r in ref])
    c_gn, s_gn = R.harmonic1(GN.centred(T.binned_of(O)))
    out["all_data"] = {"ell": b_h, "n_pairs": S.ch.n, "n_rows": S.nrow, "n_groups": S.G, "share_of_data_pairs": float(S.s0d.sum() / S.dfold.sum(axis=0)[:, 0].sum()),
                       "var_m_over_var_d_median": float(np.median(S.var_m / S.var_d)), "chi2": chi, "chi2_no_fields": chi_null, "prior_term": pr, "iterations": nit,
                       "E_over_O": R.e_over_o(E, O), "rms_O": float(np.sqrt(np.mean(GN.centred(O) ** 2))), "rms_E": float(np.sqrt(np.mean(GN.centred(E) ** 2))),
                       "cos1": c_gn.tolist(), "sin1": s_gn.tolist(), "cos1_binned_map": c_ref.tolist(), "sin1_binned_map": s_ref.tolist(), "tiers": tiers}
    a = out["all_data"]
    print("every pair (%d), all the data, ELL %.4g: rows %d in %d groups (%.1f%% of the data's pairs), var_m / var_d median %.2f ; chi2 %.1f for n - G = %d (no fields %.1f) ; rms(E)/rms(O) %.3f ; rms of O %.2e, of E %.2e"
          % (S.ch.n, b_h, S.nrow, S.G, 100 * a["share_of_data_pairs"], a["var_m_over_var_d_median"], chi, S.nrow - S.G, chi_null, a["E_over_O"], a["rms_O"], a["rms_E"]), flush=True)
    GN.print_tiers("data, ELL %.4g" % b_h, tiers)
    print("  cos amplitude of O per eta bin (x1e3): Gauss-Newton %s" % " ".join("%+.2f" % (1e3 * v) for v in c_gn))
    print("                                         binned map %s" % " ".join("%+.2f" % (1e3 * v) for v in c_ref))
    print("  sin amplitude of O per eta bin (x1e3): Gauss-Newton %s" % " ".join("%+.2f" % (1e3 * v) for v in s_gn))
    print("                                         binned map %s" % " ".join("%+.2f" % (1e3 * v) for v in s_ref))
    inner6 = [1, 2, 3, 4, 5, 6]
    inside = b_h > min(ELLS) * 1.0001
    out["tests"] = {"H3": bool(inside and b_h >= 0.0625 - 1e-9 and b_s < b_h),
                    "H4": bool(np.all(np.sign(c_gn) == np.sign(c_ref)) and np.all(np.abs(c_gn - c_ref)[inner6] < 1e-3))}
    print(out["tests"], " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nc_gn_honest_data%s.npz" % TAG), E=E, O=O, **keep)
    json.dump(out, open(os.path.join(HERE, "nc_gn_honest_data%s.json" % TAG), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    {"worldm": stage_worldm, "data": stage_data}[STAGE]()
