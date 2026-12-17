
from __future__ import annotations
"""A7: reproduce the paper's cell-selection numbers and redo them with the analytic Jacobian.

Run: py -3.10 code/ml/selection_recheck.py
Writes results/ml/selection_recheck.json
"""
import itertools, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402

JAC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_jacobian.npz"
AN = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
SUM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "selection_recheck.json"
N_DRAW = 400
SEED = 11
REL_FALLBACK = 0.01


def measured_rel():
    summ = json.loads(SUM.read_text(encoding="utf-8"))
    out = {}
    for s in summ["regions"]["jpsi"]["slices"]:
        f = s.get("fit")
        if not s.get("usable") or not f or not f.get("sigma_err"):
            continue
        ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5 * (s["abseta"][0] + s["abseta"][1]),
                                         side="right") - 1, 0, len(ETA_EDGES) - 2))
        ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5 * (s["apt"][0] + s["apt"][1]),
                                         side="right") - 1, 0, len(PT_EDGES) - 2))
        out[(ie, ip)] = float(f["sigma_err"] / f["sigma"])
    return out


def sigma_worst(J, rel, w, idx):
    A = J[list(idx)] / (rel[list(idx)] * w[list(idx)])[:, None]
    ev = np.linalg.eigvalsh(A.T @ A)
    return float(1.0 / math.sqrt(max(ev[0], 1e-300)))


def exhaust(J, rel, w, mask, k, grid):
    idxs = list(itertools.combinations(np.where(mask)[0], k))
    vals = np.array([sigma_worst(J, rel, w, S) for S in idxs])
    order = np.argsort(vals)
    bestG = [[list(map(int, grid[i])) for i in idxs[j]] for j in order[:3]]
    return dict(n_subsets=int(len(idxs)), best=float(vals[order[0]]),
                median=float(np.median(vals)), worst=float(vals[order[-1]]),
                best_cells=[list(map(int, idxs[j])) for j in order[:3]],
                best_cells_grid=bestG)


def curve(J, rel, w, mask, draws, seed):
    rng = np.random.default_rng(seed)
    avail = np.where(mask)[0]
    out = {}
    for m in range(4, len(avail) + 1):
        vals = []
        for _ in range(draws):
            S = np.sort(rng.choice(avail, size=m, replace=False))
            vals.append(sigma_worst(J, rel, w, S))
        vals = np.array(vals)
        out[str(m)] = dict(n_draws=draws, sigma_best=float(vals.min()),
                           sigma_median=float(np.median(vals)), sigma_worst=float(vals.max()))
    return out


def need_cells(cv, floor, factor):
    for m in sorted(int(k) for k in cv):
        if cv[str(m)]["sigma_median"] <= factor * floor:
            return m
    return None


def main() -> int:
    d = np.load(JAC)
    Jn, wn, cn = d["J"], d["widths"], d["cells"].astype(int)
    rel_map = measured_rel()
    reln = np.array([rel_map.get((int(a), int(b)), REL_FALLBACK) for a, b in cn])
    a = json.loads(AN.read_text(encoding="utf-8"))
    cells = a["cells"]
    th0 = np.array(a["meta"]["theta0"])
    Ja = np.array([c["J_analytic"] for c in cells])
    Jf = np.array([c["J_fitted"] for c in cells])
    wa = np.array([c["w_analytic_MeV"] for c in cells]) / 1000.0
    wf = np.array([c["w_fitted_MeV"] for c in cells]) / 1000.0
    rela = np.array([c["err_meas_pct"] / 100.0 for c in cells])
    usable = np.array([bool(c["usable"]) for c in cells])
    grid = [(int(c["ieta"]), int(c["ipt"])) for c in cells]

    grid_npz = [(int(a_), int(b_)) for a_, b_ in cn]
    cfgs = {}
    for name, J, w, rel, mask, grid in (
        ("npz", Jn, wn, reln, np.ones(20, bool), grid_npz),
        ("analytic_theta0", Ja, wa, rela, usable, grid),
        ("analytic_fitted", Jf, wf, rela, usable, grid),
    ):
        floor = sigma_worst(J, rel, w, np.arange(20)[mask])
        block = {"n_cells": int(mask.sum()), "floor_all": floor,
                 "cond_flat_1pct": None,
                 "exhaustive": {str(k): exhaust(J, rel, w, mask, k, grid) for k in (4, 5)}}
        # ratios vs floor
        block["ratios"] = {k: dict(best_over_floor=v["best"] / floor,
                                   median_over_floor=v["median"] / floor)
                           for k, v in block["exhaustive"].items()}
        # flat 1% reference condition number, same absolute convention
        A = J / (0.01 * w)[:, None]
        ev = np.linalg.eigvalsh(A[mask].T @ A[mask])
        block["cond_flat_1pct"] = float(math.sqrt(ev[-1] / max(ev[0], 1e-300)))
        cfgs[name] = block

    # exact reproduction of anchor_scaling.json (npz, measured errors, 400 random draws, seed 11)
    cvn = curve(Jn, reln, wn, np.ones(20, bool), N_DRAW, SEED)
    stored = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "anchor_scaling.json").read_text())
    repro = {
        "floor_stored": stored["all_cells"]["sigma_weakest"],
        "floor_recomputed": cfgs["npz"]["floor_all"],
        "m4_best_stored": stored["curve"]["4"]["sigma_best"],
        "m4_best_recomputed": cvn["4"]["sigma_best"],
        "m4_median_stored": stored["curve"]["4"]["sigma_median"],
        "m4_median_recomputed": cvn["4"]["sigma_median"],
        "m4_worst_stored": stored["curve"]["4"]["sigma_worst"],
        "m4_worst_recomputed": cvn["4"]["sigma_worst"],
        "all_equal": bool(abs(cfgs["npz"]["floor_all"] - stored["all_cells"]["sigma_weakest"]) < 1e-14
                          and abs(cvn["4"]["sigma_best"] - stored["curve"]["4"]["sigma_best"]) < 1e-14
                          and abs(cvn["4"]["sigma_median"] - stored["curve"]["4"]["sigma_median"]) < 1e-14),
    }
    # saturation: analytic theta0, measured, random draws so 20-cell draw = floor
    cva = curve(Ja, rela, wa, usable, 600, 20261104)
    floor_a = cfgs["analytic_theta0"]["floor_all"]
    sat = {("%.1f" % f): need_cells(cva, floor_a, f) for f in (1.1, 1.2, 1.4, 2.0, 5.0)}
    floor_n = cfgs["npz"]["floor_all"]
    satn = {("%.1f" % f): need_cells(cvn, floor_n, f) for f in (1.1, 1.2, 1.4, 2.0, 5.0)}
    # full 19-cell enumeration for floor (analytic) already = floor_a

    out = {
        "meta": {"script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/selection_recheck.py",
                 "purpose": "A7: reproduce the paper's cell-selection numbers, then redo with the analytic Jacobian",
                 "paper_lines": "paper/main.tex:356-373",
                 "metric": "sigma_worst(S) = 1/sqrt(lambda_min(F_S)), F_S = sum_c J_c J_c^T / (rel_c w_c)^2; absolute width units",
                 "units_note": "J from fisher_jacobian.npz is d sigma/d theta with sigma in GeV; analytic J likewise GeV per unit theta; w in GeV; so sigma_worst inherits the theta-unit mixing of the paper's convention",
                 "n_draws": N_DRAW, "seed": SEED},
        "paper_claims": {"best4": 2.58e-4, "median4": 1.29e-2, "floor": 2.1e-4,
                         "best4_over_floor": 1.23, "cells_for_1p4_floor": 12,
                         "cond_2537": "see results/ml/cond_number_trace.json (A3)",
                         "median_anchor_err": 0.0043, "range": [0.0017, 0.036]},
        "reproduction": repro,
        "configs": cfgs,
        "npz_curve": cvn,
        "analytic_curve": cva,
        "analytic_saturation": {"floor": floor_a, "cells_needed": sat},
        "npz_saturation": {"floor": floor_n, "cells_needed": satn},
        "verdict": {},
    }
    v = out["verdict"]
    v["paper_numbers_reproduced"] = repro["all_equal"]
    v["paper_numbers_source"] = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json (npz J, npz widths, measured per-cell relative errors, 400 random draws, seed 11)"
    v["npz_J_status"] = "invalid for eta/phi columns (A2/A3); the paper's selection numbers therefore inherit the invalid J"
    v["analytic_floor"] = floor_a
    v["analytic_best4_over_floor"] = cfgs["analytic_theta0"]["ratios"]["4"]["best_over_floor"]
    v["analytic_median4_over_floor"] = cfgs["analytic_theta0"]["ratios"]["4"]["median_over_floor"]
    v["cells_for_1p4_floor_analytic"] = sat["1.4"]
    v["best4_vs_all20_is_additivity"] = "any subset's Fisher matrix is a sum of PSD terms, so sigma_worst(S) >= sigma_worst(all); best4/all20 > 1 is a mathematical necessity, not an empirical finding"
    v["exhaustive_vs_400_draws"] = {
        "npz_best4_exhaustive": cfgs["npz"]["exhaustive"]["4"]["best"],
        "npz_best4_400draws": cvn["4"]["sigma_best"],
        "npz_median4_exhaustive": cfgs["npz"]["exhaustive"]["4"]["median"],
        "npz_median4_400draws": cvn["4"]["sigma_median"],
        "note": "the paper's numbers are 400-draw estimates; the true 4845-subset best is lower and the true median is lower, so 2.58e-4/1.29e-2 are not the exhaustive extremes"}
    v["paper_claim_check"] = {
        "floor_2p1e-4": {"reproduced": repro["floor_recomputed"], "config": "npz J, npz w, measured rel, all 20 cells", "ok": abs(repro["floor_recomputed"] - 2.0989e-4) < 1e-8},
        "best4_2p58e-4": {"reproduced": cvn["4"]["sigma_best"], "ok": abs(cvn["4"]["sigma_best"] - 2.5819e-4) < 1e-8},
        "median4_1p29e-2": {"reproduced": cvn["4"]["sigma_median"], "ok": abs(cvn["4"]["sigma_median"] - 1.2893e-2) < 1e-8},
        "ratio_1p23": {"reproduced": cvn["4"]["sigma_best"] / repro["floor_recomputed"], "ok": abs(cvn["4"]["sigma_best"] / repro["floor_recomputed"] - 1.230) < 0.002},
        "cells_12_for_1p4": {"reproduced_npz": satn["1.4"], "reproduced_analytic": sat["1.4"]},
        "cond_2537": "reproduced in results/ml/cond_number_trace.json as cond(Jn C^-1/2) with Jn=J theta0/w, 19 usable cells with measured errors plus (3,4) filled at 1%; the 438 comparison uses a different definition (cond(J theta0)), so the two numbers in the same sentence are not comparable"}
    v["analytic_replacement"] = {
        "floor": floor_a, "best4": cfgs["analytic_theta0"]["exhaustive"]["4"]["best"],
        "median4": cfgs["analytic_theta0"]["exhaustive"]["4"]["median"],
        "best4_over_floor": cfgs["analytic_theta0"]["ratios"]["4"]["best_over_floor"],
        "median4_over_floor": cfgs["analytic_theta0"]["ratios"]["4"]["median_over_floor"],
        "cells_for_1p4_floor": sat["1.4"]}
    OUT.write_text(json.dumps(out, indent=1, allow_nan=False), encoding="utf-8")
    print("floor npz %.6e  analytic %.6e" % (cfgs["npz"]["floor_all"], floor_a))
    print("npz m4 best %.6e median %.6e | analytic m4 best %.6e median %.6e" % (
        cfgs["npz"]["exhaustive"]["4"]["best"], cfgs["npz"]["exhaustive"]["4"]["median"],
        cfgs["analytic_theta0"]["exhaustive"]["4"]["best"], cfgs["analytic_theta0"]["exhaustive"]["4"]["median"]))
    print("repro all_equal", repro["all_equal"], "| stored floor", repro["floor_stored"])
    print("analytic ratios best4 %.4f median4 %.4f | cells for 1.4x floor %s" % (
        cfgs["analytic_theta0"]["ratios"]["4"]["best_over_floor"],
        cfgs["analytic_theta0"]["ratios"]["4"]["median_over_floor"], sat["1.4"]))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())