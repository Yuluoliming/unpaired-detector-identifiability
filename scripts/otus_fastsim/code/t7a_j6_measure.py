# -*- coding: utf-8 -*-
"""T7a J6: TTbar dphi diagnostics (measurements, figures).

Compares the full-record TTbar dataset (12354, calibers A and B) with the
12353 val set (event % 10 == 1) and with the full W+jets set (12355/56/57,
caliber B), following T7a section J6 items 1-3:

  1) charge-correlated deflection: median and mean of q * dphi per gen-pT bin;
  2) dphi sigma68 and P(|dphi| > 0.01) per group of |dxy|, pfRelIso04_all,
     dR(reco, gen) and gen pT, each group juxtaposed with the 12353 rows in the
     same gen cell and with the 12353 rows in the same grouping bin;
  3) the same groups for d_eta as a control.

Matching ambiguity (item 4) is read from the cache produced by
code/t7a_j6_scan_ambiguity.py.  Item 5 (conclusion and proposed proxy cut) is
written by code/t7a_j6_conclude.py from this measurement file, so that every
number in the conclusion is traceable to a measured table.

Outputs:
  verify/T7a/J6_ttbar_dphi_measurements.json
  verify/T7a/figs/J6_*.png

Usage (system python, numpy + matplotlib):
  py -3.10 code/t7a_j6_measure.py
  py -3.10 code/t7a_j6_measure.py --only ref --out tmp/j6_test_measurements.json --no-figs
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import t3_common as C  # noqa: E402

FULL_ROOT = os.path.join(ROOT, "work", "datasets", "sim1235x_muons_full_v1")
REF_ROOT = os.path.join(ROOT, "work", "datasets")  # load_npz joins root + dataset key
FIG_DIR = os.path.join(ROOT, "verify", "T7a", "figs")
OUT_DEFAULT = os.path.join(ROOT, "verify", "T7a",
                           "J6_ttbar_dphi_measurements.json")
CACHE = os.path.join(ROOT, "tmp", "t7a_j6_cache", "amb_12354.npz")
SCAN_JSON = os.path.join(ROOT, "verify", "T7a", "J6_ambiguity_scan.json")

TT_KEY = "12354_TTbar"
REF_DATASET = "sim12353_muons_v1"
WJ_KEYS = ["12355_W1JetsToLNu", "12356_W2JetsToLNu", "12357_W3JetsToLNu"]
SPLIT_VAL = 1
KEY_STRIDE = 4096

COLS_TT = ["gen_pt", "gen_eta", "gen_phi", "gen_charge", "reco_pt", "reco_eta",
           "reco_phi", "reco_charge", "pfRelIso04_all", "dxy", "dR",
           "pass_dxy", "event_index", "muon_index", "event"]
COLS_REF = COLS_TT + ["split"]
COLS_WJ = ["gen_pt", "gen_eta", "gen_phi", "gen_charge", "reco_phi", "pass_dxy"]

PT_BINS = [3.0, 3.5, 5.0, 8.0, 15.0, 40.0, 200.0]
PT_LABELS = ["3-3.5", "3.5-5", "5-8", "8-15", "15-40", "40-200", ">=200"]
FRAC_CUT = 0.01

GROUP_VARS = [
    {"name": "abs_dxy", "col": "dxy_abs", "units": "cm", "transform": "none",
     "edges": [0.0, 0.005, 0.02, 0.05, np.inf],
     "labels": ["0-0.005", "0.005-0.02", "0.02-0.05", ">0.05"]},
    {"name": "pfRelIso04_all", "col": "iso", "units": "",
     "transform": "none", "edges": [-np.inf, 0.15, 0.3, np.inf],
     "labels": ["<0.15", "0.15-0.3", ">0.3"]},
    {"name": "dR", "col": "dR", "units": "", "transform": "none",
     "edges": [0.0, 0.01, 0.03, 0.1, np.inf],
     "labels": ["0-0.01", "0.01-0.03", "0.03-0.1", ">=0.1"]},
    {"name": "gen_pt", "col": "gen_pt", "units": "GeV", "transform": "none",
     "edges": [3.0, 3.5, 5.0, 8.0, 15.0, 40.0, np.inf],
     "labels": ["3-3.5", "3.5-5", "5-8", "8-15", "15-40", ">=40"]},
]


# --------------------------------------------------------------------------
# io helpers
# --------------------------------------------------------------------------
def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    return os.path.getsize(path)


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def wrap_pi(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def load_npz(key, cols, root=FULL_ROOT, split_val=None):
    d = os.path.join(root, key)
    man = load_json(os.path.join(d, "manifest.json"))
    out = {c: [] for c in cols}
    n = 0
    for s in man["shards"]:
        z = np.load(os.path.join(d, s["file"]), allow_pickle=False)
        m = None
        if split_val is not None:
            m = np.asarray(z["split"]) == split_val
            if not m.any():
                z.close()
                continue
        for c in cols:
            a = z[c]
            out[c].append(np.asarray(a[m] if m is not None else a))
        n += int(m.sum()) if m is not None else int(s["rows"])
        z.close()
    arrs = {c: (np.concatenate(v) if v else np.empty(0)) for c, v in out.items()}
    assert n == (man["n_rows"] if split_val is None else n), (n, man["n_rows"])
    return arrs, man


def derive(arrs):
    """Derived per-row quantities used throughout J6."""
    gpt = arrs["gen_pt"].astype(np.float64)
    rpt = arrs["reco_pt"].astype(np.float64)
    gen_eta = arrs["gen_eta"].astype(np.float64)
    gen_phi = arrs["gen_phi"].astype(np.float64)
    reco_eta = arrs["reco_eta"].astype(np.float64)
    reco_phi = arrs["reco_phi"].astype(np.float64)
    d = {
        "gen_pt": gpt,
        "gen_eta": gen_eta,
        "gen_phi": gen_phi,
        "dphi": wrap_pi(reco_phi - gen_phi),
        "deta": reco_eta - gen_eta,
        "rk": np.divide(gpt, rpt, out=np.full(gpt.size, np.nan), where=rpt != 0) - 1.0,
        "q": arrs["gen_charge"].astype(np.float64),
        "q_reco": arrs["reco_charge"].astype(np.float64),
        "dxy_abs": np.abs(arrs["dxy"].astype(np.float64)),
        "iso": arrs["pfRelIso04_all"].astype(np.float64),
        "dR": arrs["dR"].astype(np.float64),
        "pass_dxy": np.asarray(arrs["pass_dxy"]).astype(np.int64),
        "cells": C.cell_of(gpt, gen_eta).astype(np.int16),
        "charge_match": (np.asarray(arrs["gen_charge"]).astype(np.int64)
                         == np.asarray(arrs["reco_charge"]).astype(np.int64)),
    }
    if "event_index" in arrs:
        d["event_index"] = np.asarray(arrs["event_index"]).astype(np.int64)
        d["muon_index"] = np.asarray(arrs["muon_index"]).astype(np.int64)
        d["keys"] = d["event_index"] * KEY_STRIDE + d["muon_index"]
    return d


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------
def qstats(v):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return {"N": 0, "med": None, "sigma68": None, "sigma_IQR": None,
                "f3": None, "f5": None, "frac_abs_gt_0p01": None}
    st = C.stats(v)
    return {"N": int(v.size), "med": st["med"], "sigma68": st["sigma68"],
            "sigma_IQR": st["sigma_IQR"], "f3": st["f3"], "f5": st["f5"],
            "frac_abs_gt_0p01": float(np.mean(np.abs(v) > FRAC_CUT))}


def qstats_charge(dphi, q):
    """Statistics of x = q*dphi (radians). Significance is DEFINED HERE:
    mean is raw (radians); sem = std(x, ddof=1)/sqrt(N); z_mean = mean/sem
    treats rows as independent; mean_over_sigma68 = mean/sigma68 is reported
    separately and is NOT used for z (no normalization by sigma68)."""
    dphi = np.asarray(dphi, np.float64)
    x = dphi * np.asarray(q, np.float64)
    out = qstats(x)
    if out["N"]:
        mean = float(np.mean(x))
        sem = (float(np.std(x, ddof=1) / np.sqrt(x.size))
               if x.size > 1 else None)
        out["mean"] = mean
        out["sem"] = sem
        out["z_mean"] = (float(mean / sem) if sem and sem > 0 else None)
        out["mean_over_sigma68"] = (
            float(mean / out["sigma68"]) if out["sigma68"] else None)
        out["frac_positive"] = float(np.mean(x > 0.0))
    else:
        out["mean"] = None
        out["sem"] = None
        out["z_mean"] = None
        out["mean_over_sigma68"] = None
        out["frac_positive"] = None
    return out


def _wls(x, y, yerr):
    """Weighted least squares y = a + b*x with weights 1/yerr^2."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    s = np.asarray(yerr, np.float64)
    w = 1.0 / (s * s)
    sw = float(w.sum())
    mx = float((w * x).sum() / sw)
    my = float((w * y).sum() / sw)
    sxx = float((w * (x - mx) ** 2).sum())
    sxy = float((w * (x - mx) * (y - my)).sum())
    if sxx <= 0:
        return None
    b = sxy / sxx
    a = my - b * mx
    chi2 = float((w * (y - a - b * x) ** 2).sum())
    n = int(x.size)
    return {
        "intercept": float(a), "slope": float(b),
        "slope_err": float(np.sqrt(1.0 / sxx)),
        "intercept_err": float(np.sqrt(1.0 / sw + mx * mx / sxx)),
        "chi2": chi2, "ndf": max(n - 2, 0), "n_points": n,
        "z_slope": float(b * np.sqrt(sxx)),
    }


def charge_slopes(bins, min_n=100):
    """Weighted linear fits of the binned mean q*dphi vs gen pT and 1/gen pT.
    Points with N < min_n or missing sem/pt_med are dropped."""
    pts = [b for b in bins
           if b.get("N", 0) >= min_n and b.get("sem") and b.get("pt_med")]
    if len(pts) < 2:
        return {"n_points_used": 0}
    x_inv = [1.0 / b["pt_med"] for b in pts]
    x_pt = [b["pt_med"] for b in pts]
    y = [b["mean"] for b in pts]
    s = [b["sem"] for b in pts]
    return {
        "n_points_used": len(pts),
        "x_definition": "pt_med = median gen pT of the bin (GeV), min_n=100",
        "vs_inv_pt": _wls(x_inv, y, s),
        "vs_pt": _wls(x_pt, y, s),
        "units": "q*dphi in rad; slope vs 1/pt in rad*GeV; slope vs pt in rad/GeV",
    }


def ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    return float(a / b)


def bin_specs(var):
    specs = []
    e = var["edges"]
    for i in range(len(e) - 1):
        lo, hi = float(e[i]), float(e[i + 1])
        specs.append({
            "label": var["labels"][i], "lo": lo, "hi": hi,
            "lo_str": "-inf" if np.isneginf(lo) else ("%g" % lo),
            "hi_str": "inf" if np.isposinf(hi) else ("%g" % hi),
        })
    return specs


def mask_for(var, x, spec):
    return (x >= spec["lo"]) & (x < spec["hi"])


# --------------------------------------------------------------------------
# item 1: charge-correlated deflection
# --------------------------------------------------------------------------
def charge_tables(pt, dphi, q, base_mask):
    bins = [{"label": PT_LABELS[i], "lo": PT_BINS[i],
             "hi": PT_BINS[i + 1] if i + 1 < len(PT_BINS) else np.inf}
            for i in range(len(PT_LABELS))]
    # fix last bin upper edge: PT_BINS has 200 as last edge, label >=200
    bins[-1]["hi"] = np.inf
    out = {"all": qstats_charge(dphi[base_mask], q[base_mask]), "bins": []}
    for b in bins:
        m = base_mask & (pt >= b["lo"]) & (pt < b["hi"])
        e = {"label": b["label"], "lo": b["lo"], "hi": b["hi"]}
        e.update(qstats_charge(dphi[m], q[m]))
        e["pt_med"] = (float(np.median(pt[m])) if m.any() else None)
        out["bins"].append(e)
    out["slopes"] = charge_slopes(out["bins"])
    return out


def wjets_charge_tables(specs):
    """Pool the per-record q*dphi values in each gen-pT bin."""
    acc = {label: [] for label in PT_LABELS}
    acc_pt = {label: [] for label in PT_LABELS}
    n_rows = 0
    per_record = {}
    for key in WJ_KEYS:
        arrs, man = load_npz(key, COLS_WJ)
        d = wrap_pi(arrs["reco_phi"].astype(np.float64)
                    - arrs["gen_phi"].astype(np.float64))
        pt = arrs["gen_pt"].astype(np.float64)
        q = arrs["gen_charge"].astype(np.float64)
        m = np.asarray(arrs["pass_dxy"]).astype(np.int64) == 1
        per_record[key] = {"n_rows": int(pt.size), "n_rows_pass_dxy": int(m.sum())}
        for i, label in enumerate(PT_LABELS):
            lo = PT_BINS[i]
            hi = PT_BINS[i + 1] if i + 1 < len(PT_BINS) else np.inf
            mm = m & (pt >= lo) & (pt < hi)
            acc[label].append(q[mm] * d[mm])
            acc_pt[label].append(pt[mm])
        n_rows += int(m.sum())
        print("  wjets %s rows_in_caliber_B=%d" % (key, int(m.sum())), flush=True)
        del arrs, d, pt, q, m
    out = {"n_rows_pass_dxy": n_rows, "per_record": per_record, "bins": []}
    allq = np.concatenate([v for vals in acc.values() for v in vals])
    out["all"] = qstats_charge(allq, np.ones_like(allq))
    for i, label in enumerate(PT_LABELS):
        vals = np.concatenate(acc[label])
        e = {"label": label, "lo": PT_BINS[i],
             "hi": PT_BINS[i + 1] if i + 1 < len(PT_BINS) else np.inf}
        e.update(qstats_charge(vals, np.ones_like(vals)))
        pv = np.concatenate(acc_pt[label])
        e["pt_med"] = (float(np.median(pv)) if pv.size else None)
        out["bins"].append(e)
    out["slopes"] = charge_slopes(out["bins"])
    return out


# --------------------------------------------------------------------------
# items 2/3: grouped comparison against 12353
# --------------------------------------------------------------------------
def ref_cell_stats(d, mask, ncell=20):
    table = {}
    for c in list(range(ncell)) + [-1]:
        m = mask & (d["cells"] == c)
        table[c] = {"N": int(m.sum()),
                    "dphi": qstats(d["dphi"][m]),
                    "deta": qstats(d["deta"][m])}
    return table


def group_entry(tt, tt_mask, ref, ref_mask, ref_cells, var, spec, ref_cal_mask):
    m_tt = tt_mask & mask_for(var, _var_value(tt, var), spec)
    m_ref = ref_mask & mask_for(var, _var_value(ref, var), spec)
    cells_present = np.unique(tt["cells"][m_tt])
    m_ref_cells = ref_cal_mask & np.isin(ref["cells"], cells_present)
    entry = {
        "label": spec["label"], "lo": spec["lo"], "hi": spec["hi"],
        "n_tt": int(m_tt.sum()), "n_ref_same_group": int(m_ref.sum()),
        "n_ref_same_cells": int(m_ref_cells.sum()),
        "dphi_tt": qstats(tt["dphi"][m_tt]),
        "dphi_ref_same_group": qstats(ref["dphi"][m_ref]),
        "dphi_ref_same_cells": qstats(ref["dphi"][m_ref_cells]),
        "deta_tt": qstats(tt["deta"][m_tt]),
        "deta_ref_same_group": qstats(ref["deta"][m_ref]),
        "deta_ref_same_cells": qstats(ref["deta"][m_ref_cells]),
        "cells": [],
    }
    s_tt = entry["dphi_tt"]["sigma68"]
    s_rg = entry["dphi_ref_same_group"]["sigma68"]
    s_rc = entry["dphi_ref_same_cells"]["sigma68"]
    entry["sigma68_ratio_vs_same_group"] = ratio(s_tt, s_rg)
    entry["sigma68_ratio_vs_same_cells"] = ratio(s_tt, s_rc)
    if s_rc:
        entry["med_shift_over_ref_sigma68"] = (
            (entry["dphi_tt"]["med"] - entry["dphi_ref_same_cells"]["med"]) / s_rc
            if entry["dphi_tt"]["med"] is not None
            and entry["dphi_ref_same_cells"]["med"] is not None else None)
    else:
        entry["med_shift_over_ref_sigma68"] = None
    for c in cells_present:
        cc = int(c)
        sub_tt = m_tt & (tt["cells"] == c)
        sub_ref = ref_cal_mask & (ref["cells"] == c)
        cell = {
            "cell": cc,
            "in_grid": cc >= 0,
            "N_tt": int(sub_tt.sum()),
            "N_ref": int(sub_ref.sum()),
            "dphi_tt": qstats(tt["dphi"][sub_tt]),
            "dphi_ref": qstats(ref["dphi"][sub_ref]),
            "deta_tt": qstats(tt["deta"][sub_tt]),
            "deta_ref": qstats(ref["deta"][sub_ref]),
        }
        cell["dphi_sigma68_ratio"] = ratio(cell["dphi_tt"]["sigma68"],
                                           cell["dphi_ref"]["sigma68"])
        entry["cells"].append(cell)
    return entry


def _var_value(d, var):
    if var["transform"] == "abs":
        return np.abs(d[var["col"]])
    return d[var["col"]]


def group_comparison(tt, ref, cal_mask_tt, cal_mask_ref, ref_cell_table):
    out = {"variable_tables": {}}
    for var in GROUP_VARS:
        x_tt = _var_value(tt, var)
        nan_tt = int(np.isnan(x_tt).sum())
        table = {
            "variable": var["name"], "column": var["col"], "units": var["units"],
            "transform": var["transform"], "edges": [float(x) for x in var["edges"]],
            "bins": [], "n_nan_tt": nan_tt,
            "note": "dphi_ref_same_cells uses all 12353 rows in the gen cells "
                    "reached by this ttbar group, independent of the grouping "
                    "variable; dphi_ref_same_group applies the same bin on the "
                    "12353 side.",
        }
        if nan_tt:
            m = cal_mask_tt & np.isnan(x_tt)
            table["nan_group"] = {"n_tt": int(m.sum()),
                                  "dphi_tt": qstats(tt["dphi"][m]),
                                  "deta_tt": qstats(tt["deta"][m])}
        for spec in bin_specs(var):
            table["bins"].append(
                group_entry(tt, cal_mask_tt, ref, cal_mask_ref, ref_cell_table,
                            var, spec, cal_mask_ref))
        out["variable_tables"][var["name"]] = table
    return out


# --------------------------------------------------------------------------
# item 4: matching ambiguity
# --------------------------------------------------------------------------
def ambiguity_section(tt, masks, out):
    if not os.path.exists(CACHE):
        out["matching_ambiguity"] = {"status": "cache_missing", "cache": CACHE}
        return
    z = np.load(CACHE, allow_pickle=False)
    ck = np.asarray(z["keys"], dtype=np.int64)
    tt_keys = tt["keys"]
    order = np.argsort(ck)
    ck_sorted = ck[order]
    pos = np.searchsorted(ck_sorted, tt_keys)
    pos = np.clip(pos, 0, ck_sorted.size - 1)
    matched = ck_sorted[pos] == tt_keys
    amb_final = np.zeros(tt_keys.size, dtype=bool)
    amb_any = np.zeros(tt_keys.size, dtype=bool)
    min_final = np.full(tt_keys.size, np.inf, dtype=np.float64)
    min_any = np.full(tt_keys.size, np.inf, dtype=np.float64)
    amb_final[matched] = np.asarray(z["amb_final"])[order][pos[matched]]
    amb_any[matched] = np.asarray(z["amb_any"])[order][pos[matched]]
    min_final[matched] = np.asarray(z["min_dR_final"])[order][pos[matched]]
    min_any[matched] = np.asarray(z["min_dR_any"])[order][pos[matched]]
    scan = load_json(SCAN_JSON) if os.path.exists(SCAN_JSON) else {}
    sec = {
        "cache": os.path.relpath(CACHE, ROOT).replace("\\", "/"),
        "scan_json": os.path.relpath(SCAN_JSON, ROOT).replace("\\", "/"),
        "n_rows_tt": int(tt_keys.size),
        "n_rows_matched": int(matched.sum()),
        "fraction_matched": float(matched.mean()) if tt_keys.size else None,
        "alignment_note": "row order is the derive order; keys = event_index * "
                          "%d + muon_index; a sorted search is used and the "
                          "matched fraction is reported" % KEY_STRIDE,
        "scan_summary": scan.get("summary"),
        "scan_counters": scan.get("counters"),
        "by_caliber": {},
    }
    for cal, m0 in masks.items():
        d = {"n_rows": int(m0.sum())}
        for flag_name, flag in (("amb_final", amb_final), ("amb_any", amb_any)):
            for val, tag in ((True, "yes"), (False, "no")):
                m = m0 & (flag == val)
                d["%s_%s" % (flag_name, tag)] = {
                    "n": int(m.sum()),
                    "fraction_of_caliber": float(m.sum() / max(1, m0.sum())),
                    "dphi": qstats(tt["dphi"][m]),
                    "deta": qstats(tt["deta"][m]),
                }
        # rows with |dphi| > 0.01: fraction ambiguous
        for flag_name, flag in (("amb_final", amb_final), ("amb_any", amb_any)):
            tail = m0 & (np.abs(tt["dphi"]) > FRAC_CUT)
            d["%s_tail_gt_0p01" % flag_name] = {
                "n_tail": int(tail.sum()),
                "n_tail_ambiguous": int((tail & flag).sum()),
                "fraction_ambiguous_in_tail": (float((tail & flag).sum()
                                                     / max(1, tail.sum()))),
            }
        # by min dR to a final-state gen muon (only finite values)
        bins = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]
        rows = []
        finite = np.isfinite(min_final)
        for i in range(len(bins)):
            lo = bins[i]
            hi = bins[i + 1] if i + 1 < len(bins) else np.inf
            m = m0 & finite & (min_final >= lo) & (min_final < hi)
            rows.append({"label": "%g-%g" % (lo, hi) if np.isfinite(hi) else ">=%g" % lo,
                         "lo": lo, "hi": hi, "n": int(m.sum()),
                         "dphi": qstats(tt["dphi"][m]),
                         "deta": qstats(tt["deta"][m])})
        m_inf = m0 & ~finite
        rows.append({"label": "no other gen muon", "lo": None, "hi": None,
                     "n": int(m_inf.sum()),
                     "dphi": qstats(tt["dphi"][m_inf]),
                     "deta": qstats(tt["deta"][m_inf])})
        d["by_min_dR_final"] = rows
        sec["by_caliber"][cal] = d
    out["matching_ambiguity"] = sec


# --------------------------------------------------------------------------
# item 5 input: proxy-cut scan
# --------------------------------------------------------------------------
def cut_scan(tt, ref, masks_tt, masks_ref, thresholds):
    out = {"thresholds_cm": thresholds, "by_caliber": {}}
    for cal in masks_tt:
        rows = []
        for t in thresholds:
            m_tt = masks_tt[cal] & (tt["dxy_abs"] < t)
            m_ref = masks_ref[cal] & (ref["dxy_abs"] < t)
            e = {"threshold_cm": t,
                 "expression": "|dxy| < %g cm" % t,
                 "n_tt": int(m_tt.sum()), "n_ref": int(m_ref.sum()),
                 "dphi_tt": qstats(tt["dphi"][m_tt]),
                 "dphi_ref": qstats(ref["dphi"][m_ref]),
                 "deta_tt": qstats(tt["deta"][m_tt]),
                 "deta_ref": qstats(ref["deta"][m_ref])}
            st = e["dphi_tt"]["sigma68"]
            sr = e["dphi_ref"]["sigma68"]
            e["sigma68_diff"] = (None if (st is None or sr is None) else float(st - sr))
            e["sigma68_ratio"] = ratio(st, sr)
            ft = e["dphi_tt"]["frac_abs_gt_0p01"]
            fr = e["dphi_ref"]["frac_abs_gt_0p01"]
            e["frac_diff"] = (None if (ft is None or fr is None) else float(ft - fr))
            e["frac_ratio"] = ratio(ft, fr)
            e["retained_fraction_tt"] = float(m_tt.sum() / max(1, masks_tt[cal].sum()))
            e["retained_fraction_ref"] = float(m_ref.sum() / max(1, masks_ref[cal].sum()))
            rows.append(e)
        out["by_caliber"][cal] = rows
    return out


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------
def make_figures(tt, ref, masks_tt, masks_ref, wj_charge, dd, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    figs = []

    # --- fig 1: dphi distributions -------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5.5))
    lo, hi, nb = -0.06, 0.06, 600
    edges = np.linspace(lo, hi, nb + 1)
    series = [("ttbar A", tt["dphi"][masks_tt["A"]], "C3", "-"),
              ("ttbar B", tt["dphi"][masks_tt["B"]], "C3", "--"),
              ("12353 val A", ref["dphi"][masks_ref["A"]], "C0", "-"),
              ("12353 val B", ref["dphi"][masks_ref["B"]], "C0", "--")]
    for label, v, color, ls in series:
        h, _ = np.histogram(v, bins=edges)
        x = 0.5 * (edges[1:] + edges[:-1])
        ok = h > 0
        ax.plot(x[ok], h[ok] / max(1, v.size) / (edges[1] - edges[0]),
                ls=ls, color=color, lw=1.2, label="%s (N=%d)" % (label, v.size))
    ax.set_yscale("log")
    ax.set_xlabel(r"$\Delta\phi$ = wrap(reco $\phi$ - gen $\phi$)")
    ax.set_ylabel("probability per bin")
    ax.set_title("J6: $\\Delta\\phi$ distributions (TTbar 12354 vs DYJets 12353 val)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    path = os.path.join(out_dir, "J6_dphi_distributions.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figs.append({"file": os.path.relpath(path, ROOT).replace("\\", "/"),
                 "description": "dphi distributions, TTbar A/B vs 12353 val A/B; "
                                "log y, normalised per sample; top 60 mrad shown"})

    # --- fig 2: sigma68 and tail fraction vs |dxy| ----------------------
    var = GROUP_VARS[0]
    specs = bin_specs(var)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(specs))
    for cal, color, ls in (("A", "C3", "-"), ("B", "C3", "--")):
        vals = []
        refvals = []
        for spec in specs:
            mt = masks_tt[cal] & mask_for(var, tt["dxy_abs"], spec)
            mr = masks_ref[cal] & mask_for(var, ref["dxy_abs"], spec)
            vals.append(qstats(tt["dphi"][mt]))
            refvals.append(qstats(ref["dphi"][mr]))
        ax = axes[0]
        ax.plot(x, [v["sigma68"] for v in vals], ls=ls, color=color,
                marker="o", label="ttbar %s" % cal)
        ax.plot(x, [v["sigma68"] for v in refvals], ls=ls,
                color="C0" if cal == "A" else "C0", marker="s",
                alpha=0.8 if cal == "A" else 0.5, label="12353 val %s" % cal)
        ax = axes[1]
        ax.plot(x, [v["frac_abs_gt_0p01"] for v in vals], ls=ls, color=color,
                marker="o", label="ttbar %s" % cal)
        ax.plot(x, [v["frac_abs_gt_0p01"] for v in refvals], ls=ls, color="C0",
                marker="s", alpha=0.8 if cal == "A" else 0.5,
                label="12353 val %s" % cal)
    for ax, ylab, title in ((axes[0], r"$\sigma_{68}(\Delta\phi)$", "width"),
                            (axes[1], r"$P(|\Delta\phi|>0.01)$", "tail fraction")):
        ax.set_xticks(x)
        ax.set_xticklabels([s["label"] for s in specs])
        ax.set_xlabel("|dxy| bins [cm]")
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("J6: dphi vs |dxy| (A = all rows, B = pass_dxy == 1)")
    path = os.path.join(out_dir, "J6_dphi_vs_dxy.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figs.append({"file": os.path.relpath(path, ROOT).replace("\\", "/"),
                 "description": "sigma68(dphi) and P(|dphi|>0.01) vs |dxy| bins "
                                "for TTbar A/B and 12353 val A/B"})

    # --- fig 3: q*dphi vs gen pT ---------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = [b["label"] for b in wj_charge["bins"]]
    xt = np.arange(len(labels))
    series = [
        ("ttbar A", dd["ttbar_A_charge"]["bins"], "C3", "o", "-"),
        ("ttbar B", dd["ttbar_B_charge"]["bins"], "C3", "s", "--"),
        ("12353 val A", dd["ref_A_charge"]["bins"], "C0", "o", "-"),
        ("12353 val B", dd["ref_B_charge"]["bins"], "C0", "s", "--"),
        ("W+jets full B", wj_charge["bins"], "C2", "d", ":"),
    ]
    for label, bins, color, marker, ls in series:
        ax = axes[0]
        ax.plot(xt, [b["med"] for b in bins], color=color, marker=marker,
                ls=ls, label=label, ms=4)
        ax = axes[1]
        ax.plot(xt, [b["sigma68"] for b in bins], color=color, marker=marker,
                ls=ls, label=label, ms=4)
    axes[0].set_ylabel(r"median($q\,\Delta\phi$)")
    axes[1].set_ylabel(r"$\sigma_{68}(q\,\Delta\phi)$")
    axes[0].set_title("charge-weighted deflection, median")
    axes[1].set_title("charge-weighted deflection, width")
    for ax in axes:
        ax.set_xticks(xt)
        ax.set_xticklabels(labels, rotation=20)
        ax.set_xlabel("gen pT bins [GeV]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("J6: q*dphi vs gen pT (q = gen charge)")
    path = os.path.join(out_dir, "J6_qdphi_vs_pt.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figs.append({"file": os.path.relpath(path, ROOT).replace("\\", "/"),
                 "description": "median and sigma68 of q*dphi per gen-pT bin for "
                                "TTbar A/B, 12353 val A/B and W+jets full B"})

    # --- fig 4: group controls --------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, var in zip(axes.flat, GROUP_VARS):
        specs = bin_specs(var)
        xx = np.arange(len(specs))
        for name, color, ls, m in (("A", "C3", "-", "o"), ("B", "C3", "--", "s")):
            vals = []
            for spec in specs:
                mt = masks_tt[name] & mask_for(var, _var_value(tt, var), spec)
                vals.append(qstats(tt["dphi"][mt])["sigma68"])
            ax.plot(xx, vals, color=color, ls=ls, marker=m, label="ttbar %s" % name)
        for name, color, ls, m in (("A", "C0", "-", "o"), ("B", "C0", "--", "s")):
            vals = []
            for spec in specs:
                mr = masks_ref[name] & mask_for(var, _var_value(ref, var), spec)
                vals.append(qstats(ref["dphi"][mr])["sigma68"])
            ax.plot(xx, vals, color=color, ls=ls, marker=m, alpha=0.7,
                    label="12353 val %s" % name)
        ax.set_xticks(xx)
        ax.set_xticklabels([s["label"] for s in specs], rotation=20)
        ax.set_xlabel("%s [%s]" % (var["name"], var["units"]))
        ax.set_ylabel(r"$\sigma_{68}(\Delta\phi)$")
        ax.set_yscale("log")
        ax.set_title(var["name"])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("J6: dphi width by grouping variable (control: d_eta in JSON)")
    path = os.path.join(out_dir, "J6_group_controls.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figs.append({"file": os.path.relpath(path, ROOT).replace("\\", "/"),
                 "description": "sigma68(dphi) vs |dxy|, pfRelIso04_all, dR and "
                                "gen pT for TTbar A/B and 12353 val A/B"})
    return figs


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--only", default="all", choices=["all", "ref", "wj"])
    ap.add_argument("--skip-wj", action="store_true")
    ap.add_argument("--skip-tt", action="store_true")
    ap.add_argument("--cut-thresholds", default="0.002,0.003,0.005,0.008,0.01,0.02,0.03,0.05")
    args = ap.parse_args()

    t0 = time.time()
    doc = {
        "schema": "t7a_j6_measurements_v1",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j6_measure.py",
        "generated_at_utc": utcnow(),
        "description": "J6 measurements for the TTbar dphi anomaly: charge-"
                       "correlated deflection, grouped dphi/deta comparison vs "
                       "12353 val, and matching ambiguity. The conclusion and "
                       "the proposed proxy cut are written by "
                       "code/t7a_j6_conclude.py.",
        "inputs": {},
        "definitions": {
            "dphi": "wrap_to_pi(reco_phi - gen_phi), signed",
            "deta": "reco_eta - gen_eta",
            "q": "gen charge (gen_charge), used for q*dphi",
            "sigma68": "(q84 - q16)/2", "med": "percentile(v, 50)",
            "frac_abs_gt_0p01": "mean(|dphi| > 0.01)",
            "caliber_A": "all rows", "caliber_B": "pass_dxy == 1 (|dxy| < 0.05 cm)",
            "cells": "D4 gen cells: eta_bin*5 + pt_bin on gen pT and |gen_eta|; "
                     "outside grid = -1",
        },
        "caveats": [
            "The TTbar dataset is the full record (no split); only the 12353 "
            "reference uses split == 1 (event % 10 == 1).",
            "W+jets contributes only to the q*dphi vs gen-pT table (item 1).",
            "The matching-ambiguity flags come from code/t7a_j6_scan_ambiguity.py "
            "run on the raw TTbar file.",
        ],
    }
    tt = ref = None
    masks_tt = masks_ref = {}
    if not args.skip_tt:
        print("loading TTbar full ...", flush=True)
        arrs, man = load_npz(TT_KEY, COLS_TT)
        tt = derive(arrs)
        del arrs
        masks_tt = {"A": np.ones(tt["dphi"].size, dtype=bool),
                    "B": tt["pass_dxy"] == 1}
        doc["inputs"]["ttbar"] = {
            "dataset": "sim1235x_muons_full_v1", "key": TT_KEY,
            "dir": os.path.relpath(os.path.join(FULL_ROOT, TT_KEY), ROOT).replace("\\", "/"),
            "n_rows": int(tt["dphi"].size),
            "n_rows_cut_a": int(masks_tt["A"].sum()),
            "n_rows_cut_b": int(masks_tt["B"].sum()),
            "n_events_processed": man["source"]["n_events_processed"],
            "tree_num_entries": man["source"]["tree_num_entries"],
            "entry_stop": man["source"].get("entry_stop"),
            "source_adler32_ok": man["source"].get("adler32_ok"),
        }
        print("  TTbar rows %d (B %d) in %.1f s"
              % (tt["dphi"].size, masks_tt["B"].sum(), time.time() - t0), flush=True)
    if args.only != "wj":
        print("loading 12353 val ...", flush=True)
        arrs, man = load_npz(REF_DATASET, COLS_REF, root=REF_ROOT,
                             split_val=SPLIT_VAL)
        ref = derive(arrs)
        del arrs
        masks_ref = {"A": np.ones(ref["dphi"].size, dtype=bool),
                     "B": ref["pass_dxy"] == 1}
        doc["inputs"]["reference"] = {
            "dataset": REF_DATASET, "split": "event % 10 == 1 (val)",
            "dir": os.path.relpath(os.path.join(REF_ROOT, REF_DATASET),
                                   ROOT).replace("\\", "/"),
            "n_rows": int(ref["dphi"].size),
            "n_rows_cut_a": int(masks_ref["A"].sum()),
            "n_rows_cut_b": int(masks_ref["B"].sum()),
        }
        print("  ref rows %d (B %d) in %.1f s"
              % (ref["dphi"].size, masks_ref["B"].sum(), time.time() - t0), flush=True)

    # ---------------- overall stats ----------------
    overall = {}
    for name, d, masks in (("ttbar", tt, masks_tt), ("reference", ref, masks_ref)):
        if d is None:
            continue
        e = {}
        for cal, m in masks.items():
            e[cal] = {
                "n_rows": int(m.sum()),
                "dphi": qstats(d["dphi"][m]),
                "deta": qstats(d["deta"][m]),
                "qdphi": qstats_charge(d["dphi"][m], d["q"][m]),
                "qdphi_reco_charge": qstats_charge(d["dphi"][m], d["q_reco"][m]),
                "rk": qstats(d["rk"][m]),
                "charge_mismatch_fraction": float(np.mean(~d["charge_match"][m])),
            }
        overall[name] = e
    doc["overall"] = overall

    dd = {}
    if tt is not None:
        print("charge deflection tables ...", flush=True)
        dd["ttbar_A_charge"] = charge_tables(tt["gen_pt"], tt["dphi"], tt["q"],
                                             masks_tt["A"])
        dd["ttbar_B_charge"] = charge_tables(tt["gen_pt"], tt["dphi"], tt["q"],
                                             masks_tt["B"])
    if ref is not None:
        dd["ref_A_charge"] = charge_tables(ref["gen_pt"], ref["dphi"], ref["q"],
                                           masks_ref["A"])
        dd["ref_B_charge"] = charge_tables(ref["gen_pt"], ref["dphi"], ref["q"],
                                           masks_ref["B"])
    wj_charge = None
    if not args.skip_wj and args.only in ("all", "wj"):
        print("W+jets charge deflection tables ...", flush=True)
        wj_charge = wjets_charge_tables(WJ_KEYS)
        dd["wjets_B_charge"] = wj_charge
    doc["charge_deflection"] = {
        "definition": "x = q * dphi (q = gen charge, dphi = "
                      "wrap_to_pi(reco_phi - gen_phi), radians); median, "
                      "sigma68, raw mean, sem = std(x,ddof=1)/sqrt(N), "
                      "z_mean = mean/sem (rows treated as independent), "
                      "mean_over_sigma68 = mean/sigma68 (reported, not used "
                      "for z), frac_positive per gen-pT bin; slopes are "
                      "weighted linear fits of the binned mean (weights "
                      "1/sem^2) vs gen-pT-bin median, in rad*GeV (1/pT) and "
                      "rad/GeV (pT)",
        "samples": dd,
    }

    # ---------------- group comparison ----------------
    if tt is not None and ref is not None:
        print("group comparison ...", flush=True)
        gc = {"calibers": {}}
        for cal in ("A", "B"):
            gc["calibers"][cal] = {
                "ttbar_caliber_rows": int(masks_tt[cal].sum()),
                "reference_caliber_rows": int(masks_ref[cal].sum()),
                "variable_tables": group_comparison(
                    tt, ref, masks_tt[cal], masks_ref[cal], None)["variable_tables"],
            }
        doc["group_comparison"] = gc
        print("matching ambiguity ...", flush=True)
        ambiguity_section(tt, masks_tt, doc)
        thresholds = [float(x) for x in args.cut_thresholds.split(",")]
        doc["proxy_cut_scan"] = cut_scan(tt, ref, masks_tt, masks_ref, thresholds)
        doc["proxy_cut_scan"]["note"] = (
            "scan of |dxy| < threshold applied to both the TTbar 12354 rows and "
            "the 12353 val rows; A and B calibers are independent (for B the "
            "pass_dxy == 1 rows already have |dxy| < 0.05 cm)")

    doc["elapsed_s"] = round(time.time() - t0, 1)
    if not args.no_figs and tt is not None and ref is not None and wj_charge:
        print("figures ...", flush=True)
        doc["figures"] = make_figures(tt, ref, masks_tt, masks_ref, wj_charge,
                                      dd, FIG_DIR)
    size = save_json(args.out, doc)
    print("wrote %s (%.1f MB, %.1f s)"
          % (args.out, size / 1e6, time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
