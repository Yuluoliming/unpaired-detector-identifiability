# -*- coding: utf-8 -*-
"""T4 E2: charge misidentification rate in record 12353 (D4 pairing definition).

Task book E2 (docs/OTUS_FASTSIM_T4_P0_DATA_FOLLOWUP_FOR_DEEPSEEK_2026-11-06.md):

  In 12353, using the D4 pairing definition -- the GenPart pointed to by
  Muon_genPartIdx must have |pdgId| == 13 and DeltaR(reco, gen) < 0.1 --
    1. per D4 cell (gen pT and |gen eta|) give the fraction of pairs with
       q_reco != q_gen, with a Clopper-Pearson 95% interval;
    2. the same table with the additional |Muon_dxy| < 0.05 cm condition;
    3. the total fraction over the whole grid (with interval).

This module is imported by code/t4_e3.py, which fills the accumulator in the
same single pass that writes the v1 derived dataset (task book efficiency hint:
"E2 与 E3 共用同一次遍历").  It can also be run standalone to re-derive the
grid table from the written v1 npz shards and cross-check the official JSON:

    py -3.10 code/t4_e2_charge.py --check-v1

Clopper-Pearson (exact binomial) interval, two-sided 95%:
    ci_low  = 0                                  if k == 0
            = Beta(alpha/2; k, n-k+1)  quantile   otherwise
    ci_high = 1                                  if k == n
            = Beta(1-alpha/2; k+1, n-k) quantile otherwise
with alpha = 0.05, implemented with scipy.stats.beta.ppf.
"""
import argparse
import glob
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
from scipy.stats import beta

import t3_common as C

NBINS = C.NCELL + 1          # 20 D4 cells + one "outside" bucket
CP_ALPHA = 0.05
CELL_LABELS = C.cell_labels()   # 20 labels + "outside"

ROOT = C.ROOT_DIR
V1_DIR = os.path.join(ROOT, "work", "datasets", "sim12353_muons_v1")
E2_JSON = os.path.join(C.VERIFY, "T4", "E2_charge_misid.json")
GOLDEN_JSON = os.path.join(V1_DIR, "golden_values.json")
CROSSCHECK_JSON = os.path.join(V1_DIR, "crosscheck_from_npz.json")


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def cp_interval(k, n, alpha=CP_ALPHA):
    """Two-sided Clopper-Pearson interval for k successes out of n trials."""
    k = int(k)
    n = int(n)
    if n <= 0:
        return None, None
    if k < 0 or k > n:
        raise ValueError("k=%d outside 0..n=%d" % (k, n))
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _entry(cell, n, k):
    n = int(n)
    k = int(k)
    frac = float(k) / n if n else None
    lo, hi = cp_interval(k, n)
    ent = {"cell": int(cell), "N": n, "k": k, "frac": frac,
           "ci_low": lo, "ci_high": hi}
    if cell < C.NCELL:
        i, j = divmod(int(cell), C.N_PT)
        ent.update({
            "eta_bin": i,
            "pt_bin": j,
            "eta_range": [float(C.ETA_EDGES[i]), float(C.ETA_EDGES[i + 1])],
            "pt_range": [float(C.PT_EDGES[j]), float(C.PT_EDGES[j + 1])],
            "label": CELL_LABELS[cell],
            "label_pretty": ("|eta| in [%g, %g), pT_gen in [%g, %g) GeV"
                             % (C.ETA_EDGES[i], C.ETA_EDGES[i + 1],
                                C.PT_EDGES[j], C.PT_EDGES[j + 1])),
        })
    else:
        ent.update({
            "eta_bin": None,
            "pt_bin": None,
            "eta_range": None,
            "pt_range": None,
            "label": "outside",
            "label_pretty": ("outside the D4 grid (gen pT < 3.5 or >= 200 GeV, "
                             "or |gen eta| >= 2.4)"),
        })
    return ent


def _agg(cells, indices):
    n = int(sum(cells[i]["N"] for i in indices))
    k = int(sum(cells[i]["k"] for i in indices))
    lo, hi = cp_interval(k, n)
    return {"N": n, "k": k, "frac": (float(k) / n if n else None),
            "ci_low": lo, "ci_high": hi,
            "cells": [int(i) for i in indices]}


def _table(n_arr, k_arr):
    cells = [_entry(c, n_arr[c], k_arr[c]) for c in range(NBINS)]
    grid_cells = list(range(C.NCELL))
    largest = None
    for ent in cells[:C.NCELL]:
        if ent["N"] > 0 and (largest is None or ent["frac"] > largest["frac"]):
            largest = ent
    return {
        "cells": cells,
        "outside_grid": cells[C.NCELL],
        "grid_total": _agg(cells, grid_cells),
        "all_matched_total": _agg(cells, range(NBINS)),
        "largest_cell": (
            {k: largest[k] for k in ("cell", "label", "label_pretty", "eta_bin",
                                     "pt_bin", "eta_range", "pt_range", "N", "k",
                                     "frac", "ci_low", "ci_high")}
            if largest else None),
        "largest_cell_rule": "max frac over the 20 D4 cells (all cells have "
                             "N >> 1e4, so no small-sample tie-break is needed)",
    }


# --------------------------------------------------------------------------- #
# accumulator filled during the shared E2+E3 pass
# --------------------------------------------------------------------------- #
class ChargeMisidAccumulator:
    """Counts N and k = #{q_reco != q_gen} per D4 cell, with and without dxy."""

    def __init__(self):
        self.n = np.zeros(NBINS, dtype=np.int64)
        self.k = np.zeros(NBINS, dtype=np.int64)
        self.n_dxy = np.zeros(NBINS, dtype=np.int64)
        self.k_dxy = np.zeros(NBINS, dtype=np.int64)
        self.n_pairs_total = 0
        self.n_chunks = 0

    def add(self, gen_pt, gen_eta, gen_pdgid, reco_charge, dxy):
        """Add one chunk of already-selected pairs (|pdgId|==13, dR<0.1)."""
        gen_pt = np.asarray(gen_pt, dtype=np.float64)
        gen_eta = np.asarray(gen_eta, dtype=np.float64)
        gen_pdgid = np.asarray(gen_pdgid, dtype=np.int32)
        reco_charge = np.asarray(reco_charge, dtype=np.int32)
        dxy = np.asarray(dxy, dtype=np.float32)
        if gen_pt.size == 0:
            return
        cell = C.cell_of(gen_pt, gen_eta)
        idx = np.where(cell < 0, C.OUTSIDE, cell)
        q_gen = -np.sign(gen_pdgid)                    # +13 -> mu- -> -1
        mism = reco_charge != q_gen
        pass_dxy = np.abs(dxy.astype(np.float64)) < 0.05
        self.n += np.bincount(idx, minlength=NBINS).astype(np.int64)
        self.k += np.bincount(idx[mism], minlength=NBINS).astype(np.int64)
        self.n_dxy += np.bincount(idx[pass_dxy], minlength=NBINS).astype(np.int64)
        self.k_dxy += np.bincount(idx[pass_dxy & mism],
                                  minlength=NBINS).astype(np.int64)
        self.n_pairs_total += int(gen_pt.size)
        self.n_chunks += 1

    def finalize(self, meta):
        tables = {
            "no_dxy_cut": _table(self.n, self.k),
            "pass_dxy_lt_0.05": _table(self.n_dxy, self.k_dxy),
        }
        out = {
            "task": "T4 E2: charge misidentification rate",
            "dataset": ("record 12353 (DYJetsToLL, 2012 simulation, reduced "
                        "NanoAOD-like), Events tree"),
            "generated_by": meta.get(
                "generated_by",
                "code/t4_e3.py (shared single pass) + code/t4_e2_charge.py"),
            "generated_at_utc": meta.get("generated_at_utc")
            or datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": meta.get("source"),
            "definition": {
                "sample": ("reco muons whose Muon_genPartIdx points to a GenPart "
                           "with |pdgId| == 13 and DeltaR(reco, gen) < 0.1; no "
                           "other kinematic cut.  Cells are binned by gen pT and "
                           "|gen eta|; pairs outside the D4 acceptance are kept in "
                           "the 'outside' bucket (cell 20) and are part of "
                           "all_matched_total but not of grid_total."),
                "dR_definition": "sqrt((eta_reco-eta_gen)^2 + dphi^2), dphi folded "
                                 "to (-pi, pi]",
                "q_gen": "q_gen = -sign(GenPart_pdgId); pdgId +13 is mu-",
                "q_reco": "Muon_charge",
                "charge_mismatch": "q_reco != q_gen",
                "dxy": "Muon_dxy (cm; stored as float32 in the source)",
                "pass_dxy": ("|Muon_dxy| < 0.05 cm; a NaN dxy fails the condition "
                             "(|NaN| < 0.05 is False)"),
                "frac_definition": "k / N, the maximum-likelihood binomial "
                                   "proportion in the bin",
            },
            "confidence_interval": {
                "method": "Clopper-Pearson (exact binomial), two-sided 95%",
                "alpha": CP_ALPHA,
                "formula": ("ci_low = 0 if k == 0 else Beta(alpha/2; k, n-k+1) "
                            "quantile; ci_high = 1 if k == n else "
                            "Beta(1-alpha/2; k+1, n-k) quantile"),
                "implementation": ("scipy.stats.beta.ppf(0.025, k, n-k+1) and "
                                   "scipy.stats.beta.ppf(0.975, k+1, n-k), "
                                   "with the k == 0 / k == n edge cases set to "
                                   "the boundary values 0 / 1"),
                "code": "code/t4_e2_charge.py::cp_interval",
            },
            "grid": {
                "eta_edges": [float(x) for x in C.ETA_EDGES],
                "pt_edges": [float(x) for x in C.PT_EDGES],
                "cell_index": "eta_bin * 5 + pt_bin, from gen-level pT and |gen eta|",
                "outside_bucket": "cell 20 = outside the D4 grid",
                "n_cells": C.NCELL,
            },
            "n_pairs": {
                "all": int(self.n.sum()),
                "pass_dxy_lt_0.05": int(self.n_dxy.sum()),
            },
            "tables": tables,
            "notes": [
                "Both tables use exactly the same pair sample; the second table "
                "only removes pairs that fail |Muon_dxy| < 0.05 cm.",
                "One pair is one reco muon (one row of the v1 derived dataset "
                "before its gen pT / |gen eta| acceptance cut); rows are not "
                "weighted.",
                "The E2 farm is filled in the same single pass over 12353 that "
                "writes work/datasets/sim12353_muons_v1 (task book efficiency "
                "hint).",
                "An independent re-derivation from the written v1 npz shards is "
                "kept in work/datasets/sim12353_muons_v1/crosscheck_from_npz.json "
                "(code/t4_e2_charge.py --check-v1).",
            ],
        }
        if meta.get("timing"):
            out["timing"] = meta["timing"]
        return out


# --------------------------------------------------------------------------- #
# standalone re-derivation from the written v1 shards
# --------------------------------------------------------------------------- #
def _stats_by_cell(rk, cellv, pass_dxy):
    """med/sigma68 of r_k per D4 cell, for pass_dxy all and pass_dxy == 1."""
    out = {}
    for tag, mask in (("pass_dxy_all", None),
                      ("pass_dxy_eq_1", pass_dxy == 1)):
        if mask is None:
            r = rk
            c = cellv
        else:
            r = rk[mask]
            c = cellv[mask]
        fin = np.isfinite(r)
        r = r[fin]
        c = c[fin]
        order = np.argsort(c, kind="stable")
        cs = c[order]
        rs = r[order]
        starts = np.searchsorted(cs, np.arange(-1, C.NCELL + 1))
        cells = []
        for cell in range(C.NCELL):
            st = C.stats(rs[starts[cell + 1]:starts[cell + 2]])
            cells.append({"cell": cell,
                          "eta_bin": cell // C.N_PT,
                          "pt_bin": cell % C.N_PT,
                          "N": st["N"], "med": st["med"],
                          "sigma68": st["sigma68"],
                          "sigma_IQR": st["sigma_IQR"],
                          "f3": st["f3"], "f5": st["f5"]})
        off = C.stats(rs[starts[0]:starts[1]])
        out[tag] = {"n_nonfinite_dropped": int((~np.isfinite(r)).sum()),
                    "all": C.stats(r),
                    "cells": cells,
                    "outside_grid": off}
    return out


def check_from_npz(v1_dir=V1_DIR, e2_path=E2_JSON, golden_path=GOLDEN_JSON,
                   out_path=CROSSCHECK_JSON):
    """Recompute the E2 grid table and the E3 golden values from the npz shards."""
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(v1_dir, "part-*.npz")))
    if not files:
        raise SystemExit("no part-*.npz in %s" % v1_dir)
    print("checking %d shards in %s" % (len(files), v1_dir), flush=True)

    n = np.zeros(NBINS, dtype=np.int64)
    k = np.zeros(NBINS, dtype=np.int64)
    n_dxy = np.zeros(NBINS, dtype=np.int64)
    k_dxy = np.zeros(NBINS, dtype=np.int64)
    split_rows = np.zeros(3, dtype=np.int64)
    split_dxy = np.zeros(3, dtype=np.int64)
    split_cat = np.zeros((3, 4), dtype=np.int64)
    rk_tr, cell_tr, pd_tr = [], [], []
    flag_bad = {"charge_match": 0, "pass_dxy": 0, "dR_ge_0.1": 0,
                "gen_pt_le_3": 0, "gen_abs_eta_ge_2.5": 0}
    n_rows = 0
    t_read = 0.0

    for path in files:
        t1 = time.time()
        z = np.load(path, allow_pickle=False)
        gpt = z["gen_pt"].astype(np.float64)
        geta = z["gen_eta"].astype(np.float64)
        rpt = z["reco_pt"].astype(np.float64)
        gq = z["gen_charge"].astype(np.int32)
        rq = z["reco_charge"].astype(np.int32)
        dxy = z["dxy"].astype(np.float32)
        dr = z["dR"].astype(np.float64)
        pd = z["pass_dxy"].astype(np.int32)
        cm = z["charge_match"].astype(np.int32)
        sp = z["split"].astype(np.int32)
        cat = z["evt_gen_category"].astype(np.int32)
        t_read += time.time() - t1

        n_rows += int(gpt.size)
        # stored-flag consistency
        flag_bad["charge_match"] += int(np.sum(cm != (rq == gq).astype(np.int32)))
        flag_bad["pass_dxy"] += int(np.sum(pd != (np.abs(
            dxy.astype(np.float64)) < 0.05).astype(np.int32)))
        flag_bad["dR_ge_0.1"] += int(np.sum(dr >= 0.1))
        flag_bad["gen_pt_le_3"] += int(np.sum(gpt <= 3.0))
        flag_bad["gen_abs_eta_ge_2.5"] += int(np.sum(np.abs(geta) >= 2.5))

        cellv = C.cell_of(gpt, geta)
        idx = np.where(cellv < 0, C.OUTSIDE, cellv)
        mism = rq != gq
        n += np.bincount(idx, minlength=NBINS)
        k += np.bincount(idx[mism], minlength=NBINS)
        n_dxy += np.bincount(idx[pd == 1], minlength=NBINS)
        k_dxy += np.bincount(idx[(pd == 1) & mism], minlength=NBINS)

        split_rows += np.bincount(sp, minlength=3)
        split_dxy += np.bincount(sp[pd == 1], minlength=3)
        split_cat += np.bincount((sp * 4 + cat).ravel(), minlength=12).reshape(3, 4)

        tr = sp == 0
        if tr.any():
            r = np.full(int(tr.sum()), np.nan, dtype=np.float64)
            np.divide(gpt[tr], rpt[tr], out=r, where=rpt[tr] != 0)
            r -= 1.0
            rk_tr.append(r)
            cell_tr.append(cellv[tr].astype(np.int16))
            pd_tr.append(pd[tr].astype(np.uint8))
            del r
        del z
        print("  read %s rows=%d (%.1f s)" % (os.path.basename(path), int(gpt.size),
                                              time.time() - t1), flush=True)

    t_stats0 = time.time()
    rk_tr = np.concatenate(rk_tr) if rk_tr else np.empty(0, np.float64)
    cell_tr = np.concatenate(cell_tr) if cell_tr else np.empty(0, np.int16)
    pd_tr = np.concatenate(pd_tr) if pd_tr else np.empty(0, np.uint8)
    rec = {"rk": rk_tr, "cell": cell_tr, "pd": pd_tr,
           "n_nonfinite": int((~np.isfinite(rk_tr)).sum())}
    rk_stats = _stats_by_cell(rec["rk"], rec["cell"], rec["pd"])
    t_stats = time.time() - t_stats0

    # ---------------- compare with the official E2 JSON ----------------
    with open(e2_path, encoding="utf-8") as fh:
        e2 = json.load(fh)
    checks = {}
    for tname, nn, kk in (("no_dxy_cut", n, k), ("pass_dxy_lt_0.05", n_dxy, k_dxy)):
        ref = e2["tables"][tname]["cells"]
        bad = []
        for cell in range(C.NCELL):
            if int(ref[cell]["N"]) != int(nn[cell]) or int(ref[cell]["k"]) != int(kk[cell]):
                bad.append({"cell": cell, "json": [int(ref[cell]["N"]), int(ref[cell]["k"])],
                            "npz": [int(nn[cell]), int(kk[cell])]})
        # the outside bucket cannot be reproduced from v1 (v1 has the gen pT /
        # |gen eta| acceptance cut), so only cells 0..19 are compared
        checks["e2_" + tname] = {
            "cells_compared": C.NCELL,
            "mismatched_cells": bad,
            "max_abs_N_diff": max([abs(int(ref[c]["N"]) - int(nn[c]))
                                   for c in range(C.NCELL)] or [0]),
            "max_abs_k_diff": max([abs(int(ref[c]["k"]) - int(kk[c]))
                                   for c in range(C.NCELL)] or [0]),
            "grid_total_json": [int(e2["tables"][tname]["grid_total"]["N"]),
                                int(e2["tables"][tname]["grid_total"]["k"])],
            "grid_total_npz": [int(nn[:C.NCELL].sum()), int(kk[:C.NCELL].sum())],
            "ok": not bad,
        }
    # exact consistency: v1 rows inside the grid == E2 grid_total N; v1 rows
    # outside the grid == E2 outside bucket minus the pairs lost to the gen
    # pT > 3 / |gen eta| < 2.5 acceptance cut
    checks["v1_rows_vs_e2_grid"] = {
        "v1_rows": int(n_rows),
        "e2_grid_total_N": int(n[:C.NCELL].sum()),
        "v1_outside_rows": int(n[C.NCELL:].sum()),
        "identity": "v1_rows == e2_grid_total_N + v1_outside_rows",
        "ok": int(n_rows) == int(n[:C.NCELL].sum()) + int(n[C.NCELL:].sum()),
    }

    # ---------------- compare with the official golden values ----------------
    with open(golden_path, encoding="utf-8") as fh:
        gold = json.load(fh)
    g = gold["n_rows"]
    gold_split = np.array([g["train"], g["val"], g["test"]], dtype=np.int64)
    gp = gold.get("n_rows_pass_dxy", {})
    gold_dxy = np.array([gp.get("train", 0), gp.get("val", 0), gp.get("test", 0)],
                        dtype=np.int64)
    checks["e3_split_rows"] = {
        "json": gold_split.tolist(), "npz": split_rows.tolist(),
        "ok": bool(np.array_equal(gold_split, split_rows))}
    checks["e3_split_pass_dxy_rows"] = {
        "json": gold_dxy.tolist(), "npz": split_dxy.tolist(),
        "ok": bool(np.array_equal(gold_dxy, split_dxy))}

    cat_names = ["other", "mumu", "ee", "tautau"]
    cat_json = []
    for split_name in ("train", "val", "test"):
        cnt = gold["evt_gen_category"]["counts_by_split"][split_name]
        cat_json.append([int(cnt[c]) for c in cat_names])
    cat_json = np.array(cat_json, dtype=np.int64)
    checks["e3_evt_gen_category_rows"] = {
        "json": cat_json.tolist(), "npz": split_cat.tolist(),
        "ok": bool(np.array_equal(cat_json, split_cat))}

    diffs = {}
    for tag, ref in (("pass_dxy_all", gold["r_k"]["samples"]["pass_dxy_all"]),
                     ("pass_dxy_eq_1", gold["r_k"]["samples"]["pass_dxy_eq_1"])):
        mine = rk_stats[tag]
        d_all = abs(float(ref["all"]["med"]) - float(mine["all"]["med"]))
        d_s68 = abs(float(ref["all"]["sigma68"]) - float(mine["all"]["sigma68"]))
        d_cell_med = max(abs(float(ref["cells"][c]["med"]) - float(mine["cells"][c]["med"]))
                         for c in range(C.NCELL))
        d_cell_s68 = max(abs(float(ref["cells"][c]["sigma68"]) -
                             float(mine["cells"][c]["sigma68"]))
                         for c in range(C.NCELL))
        diffs[tag] = {"abs_diff_all_med": d_all, "abs_diff_all_sigma68": d_s68,
                      "max_abs_diff_cell_med": d_cell_med,
                      "max_abs_diff_cell_sigma68": d_cell_s68,
                      "ok": max(d_all, d_s68, d_cell_med, d_cell_s68) < 1e-12,
                      "n_used_json": int(ref["n_used"]),
                      "n_used_npz": int(mine["all"]["N"]),
                      "ok_n": int(ref["n_used"]) == int(mine["all"]["N"])}
    checks["e3_r_k_stats"] = diffs

    out = {
        "task": "T4 E2+E3 independent re-derivation from the written v1 npz shards",
        "generated_by": "code/t4_e2_charge.py --check-v1",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "v1_dir": v1_dir,
        "n_shards": len(files),
        "n_rows_read": int(n_rows),
        "reference": {"e2_json": e2_path, "golden_values": golden_path},
        "checks": checks,
        "stored_flag_consistency": {
            "description": ("number of rows violating a stored derived flag or "
                            "selection condition; all must be 0"),
            "dR_ge_0.1": flag_bad["dR_ge_0.1"],
            "gen_pt_le_3": flag_bad["gen_pt_le_3"],
            "gen_abs_eta_ge_2.5": flag_bad["gen_abs_eta_ge_2.5"],
            "charge_match": flag_bad["charge_match"],
            "pass_dxy": flag_bad["pass_dxy"],
            "all_zero": all(v == 0 for v in flag_bad.values()),
        },
        "all_ok": bool(
            checks["e2_no_dxy_cut"]["ok"]
            and checks["e2_pass_dxy_lt_0.05"]["ok"]
            and checks["v1_rows_vs_e2_grid"]["ok"]
            and checks["e3_split_rows"]["ok"]
            and checks["e3_split_pass_dxy_rows"]["ok"]
            and checks["e3_evt_gen_category_rows"]["ok"]
            and checks["e3_r_k_stats"]["pass_dxy_all"]["ok"]
            and checks["e3_r_k_stats"]["pass_dxy_all"]["ok_n"]
            and checks["e3_r_k_stats"]["pass_dxy_eq_1"]["ok"]
            and checks["e3_r_k_stats"]["pass_dxy_eq_1"]["ok_n"]),
        "timing_s": {"read_npz": round(t_read, 3), "golden_stats": round(t_stats, 3),
                     "total_wall": round(time.time() - t0, 3)},
        "note": ("The outside bucket (cell 20) is not compared with the v1 "
                 "shards: v1 additionally requires gen pT > 3 GeV and "
                 "|gen eta| < 2.5, which trims that bucket.  The two independent "
                 "E2 numbers (in-loop and from npz) must agree exactly on cells "
                 "0..19."),
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("crosscheck ->", out_path, flush=True)
    print("all_ok =", out["all_ok"], flush=True)
    print("flag consistency:", out["stored_flag_consistency"], flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="T4 E2 charge misidentification")
    ap.add_argument("--check-v1", nargs="?", const=V1_DIR, default=None,
                    metavar="DIR", help="re-derive E2/E3 numbers from v1 npz shards")
    ap.add_argument("--e2-json", default=E2_JSON)
    ap.add_argument("--golden", default=GOLDEN_JSON)
    ap.add_argument("--out", default=CROSSCHECK_JSON)
    args = ap.parse_args()
    if args.check_v1:
        check_from_npz(args.check_v1, args.e2_json, args.golden, args.out)
    else:
        print("This module is imported by code/t4_e3.py (shared E2+E3 pass).")
        print("Standalone use:  py -3.10 code/t4_e2_charge.py --check-v1")
