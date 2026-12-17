# -*- coding: utf-8 -*-
"""T4c K5: cross-check the K4 biased priors against the unbiased T4b priors.

K5-1 kinematics: weighted two-sample KS (self-implemented) in the onium
      pT 3-8 GeV region, for onium pT, |y|, single-muon pT, single-muon |eta|,
      separately for the noFSR and FSR priors.  The unbiased sample gets the
      same K4 storage filter (both muons pT>2.5, |eta|<2.5) so that the two
      populations are comparable; the fraction removed is reported.
K5-2 peaks: same smear + binning + fit as K6, comparing mu and sigma between
      the biased (weighted) and unbiased (weight=1) samples per anchor cell,
      with pull = (x_bias - x_unb) / sqrt(err_bias^2 + err_unb^2).
K5-3 verdict: |pull| < 3 is consistent; disagreements are listed as they are
      (the bias parameters are never tuned to force agreement).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import t4c_k6_common as K      # noqa: E402
import t4c_k6_run as R         # noqa: E402
import t4b_g4_common as C      # noqa: E402

STATE_ORDER = ("jpsi", "psi2s", "ups1s")
MODELS = K.ROLES
SIDES = K.SIDES
PT_REGION = (3.0, 8.0)
MU_PT_MIN = 2.5
MU_ETA_MAX = 2.5
PULL_LIMIT = 3.0
K5_JSON = K.K5_JSON


def log(msg):
    print(str(msg), flush=True)


# --------------------------------------------------------------------------- #
# K5-1  kinematics (prior level, before smearing)
# --------------------------------------------------------------------------- #
def prior_columns(state, kind, side):
    """Load the onia prior columns used by K5-1 (no smearing)."""
    paths = R.side_paths(state, kind, side)
    p = K.load_priors(paths, state, with_weight=(kind == "biased"),
                      need_weight=(kind == "biased"))
    w = p.get("weight")
    if w is None:
        w = np.ones(p["n"], dtype=np.float64)
    return {"pt": np.asarray(p["pt"], dtype=np.float64),
            "y": np.asarray(p["y"], dtype=np.float64),
            "pt1": np.asarray(p["pt1"], dtype=np.float64),
            "eta1": np.asarray(p["eta1"], dtype=np.float64),
            "pt2": np.asarray(p["pt2"], dtype=np.float64),
            "eta2": np.asarray(p["eta2"], dtype=np.float64),
            "w": np.asarray(w, dtype=np.float64),
            "n": int(p["n"]),
            "inputs": [K.file_record(x, "prior") for x in paths]}


def storage_mask(c):
    return ((c["pt1"] > MU_PT_MIN) & (np.abs(c["eta1"]) < MU_ETA_MAX) &
            (c["pt2"] > MU_PT_MIN) & (np.abs(c["eta2"]) < MU_ETA_MAX))


def region_mask(c):
    return (c["pt"] >= PT_REGION[0]) & (c["pt"] <= PT_REGION[1])



def _var_arrays(c, var, mask):
    pt, y = c["pt"][mask], c["y"][mask]
    w = c["w"][mask]
    if var == "onium_pt":
        return pt, w
    if var == "abs_y":
        return np.abs(y), w
    pt1 = c["pt1"][mask]
    pt2 = c["pt2"][mask]
    if var == "mu_pt":
        return np.concatenate([pt1, pt2]), np.concatenate([w, w])
    if var == "abs_mu_eta":
        return (np.concatenate([np.abs(c["eta1"][mask]), np.abs(c["eta2"][mask])]),
                np.concatenate([w, w]))
    raise ValueError(var)


VAR_LABELS = {
    "onium_pt": "onium pT [GeV] (prior)",
    "abs_y": "|y| (onium)",
    "mu_pt": "single muon pT [GeV] (prior)",
    "abs_mu_eta": "single muon |eta| (prior)",
}


def run_ks_state(state, use_cache=True):
    out = {"label": K.REF_STATES[state]["label"], "region": list(PT_REGION),
           "storage_filter": {"mu_pt_min": MU_PT_MIN, "mu_abs_eta_max": MU_ETA_MAX,
                              "note": "applied to the unbiased sample as well"},
           "sides": {}}
    for side in SIDES:
        cb = prior_columns(state, "biased", side)
        cu = prior_columns(state, "ref", side)
        sb = storage_mask(cb)
        su = storage_mask(cu)
        rb = region_mask(cb) & sb
        ru = region_mask(cu) & su
        sw_all_b = float(cb["w"][sb].sum())
        sw_all_u = float(cu["w"][su].sum())
        side_out = {
            "inputs_biased": cb["inputs"], "inputs_unbiased": cu["inputs"],
            "n_biased": cb["n"], "n_unbiased": cu["n"],
            "n_biased_stored": int(np.count_nonzero(sb)),
            "n_unbiased_stored": int(np.count_nonzero(su)),
            "frac_unbiased_removed_by_storage": float(1.0 - np.count_nonzero(su) / cu["n"]),
            "sum_w_biased_stored": sw_all_b,
            "n_biased_in_region": int(np.count_nonzero(rb)),
            "n_unbiased_in_region": int(np.count_nonzero(ru)),
            "frac_biased_in_region": (float(cb["w"][rb].sum() / sw_all_b) if sw_all_b else None),
            "frac_unbiased_in_region": (float(np.count_nonzero(ru) / np.count_nonzero(su))
                                        if np.count_nonzero(su) else None),
            "variables": {},
        }
        for var in VAR_LABELS:
            xb, wb = _var_arrays(cb, var, rb)
            xu, wu = _var_arrays(cu, var, ru)
            ks = K.weighted_ks(xb, wb, xu, wu)
            ks["label"] = VAR_LABELS[var]
            ks["quantiles_biased"] = K.weighted_quantiles(xb, wb)
            ks["quantiles_unbiased"] = K.weighted_quantiles(xu, wu)
            ks["median_shift"] = _median_shift(ks["quantiles_biased"], ks["quantiles_unbiased"])
            side_out["variables"][var] = ks
        out["sides"][side] = side_out
    return out


def _median_shift(qb, qu):
    if not qb or not qu:
        return None
    b = qb.get("0.5")
    u = qu.get("0.5")
    if b is None or u is None or u == 0:
        return None
    return {"value": float((b - u) / u), "biased_median": b, "unbiased_median": u}


# --------------------------------------------------------------------------- #
# K5-2  peak position / width per anchor cell
# --------------------------------------------------------------------------- #
def g4_cell_map(state):
    """T4b G4 per-cell status (read-only reference), keyed by (ieta, ipt)."""
    g4 = K.read_json(K.G4_JSON)
    rows = ((g4.get("resonances", {}).get(state, {}) or {}).get("cells", []) or [])
    out = {}
    for r in rows:
        try:
            out[(int(r["ieta"]), int(r["ipt"]))] = {
                "status": r.get("status"),
                "n_window_noFSR": r.get("n_window_noFSR", r.get("n_pairs_noFSR")),
                "n_window_FSR": r.get("n_window_FSR", r.get("n_pairs_FSR")),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _fit_pair(ref_blk, bias_blk, spec, model, tag):
    fr = K.fit_w(ref_blk["h"], spec, model, tag + "_unbiased", ref_blk["ws"],
                 m_ref=ref_blk["m_ref"])
    fb = K.fit_w(bias_blk["h"], spec, model, tag + "_biased", bias_blk["ws"],
                 m_ref=bias_blk["m_ref"])
    pulls = {}
    for key in ("mu", "sigma"):
        if fr.get("converged") and fb.get("converged"):
            er = fr.get(key + "_err")
            eb = fb.get(key + "_err")
            if er is not None and eb is not None and (er * er + eb * eb) > 0:
                pulls[key] = {"value": float((fb[key] - fr[key]) / math.hypot(er, eb)),
                              "x_biased": fb[key], "x_unbiased": fr[key],
                              "err_biased": eb, "err_unbiased": er}
            else:
                pulls[key] = {"value": None, "reason": "zero/absent fit error"}
        else:
            why = (fr.get("error") if not fr.get("converged") else None) or \
                  (fb.get("error") if not fb.get("converged") else None) or \
                  "fit not converged"
            pulls[key] = {"value": None, "reason": why}
    return {"unbiased": fr, "biased": fb, "pull": pulls}


def run_peaks_state(state, use_cache=True, refresh=False):
    checks = R.k4_inputs_ready(state)
    if not all(c["exists"] for c in checks.values()):
        return {"status": "blocked", "reason": "K4 biased products missing",
                "inputs": checks}
    spec = K.REF_STATES[state]["region"]
    data = {}
    for side in SIDES:
        data[(side, "unbiased")] = R.prepare_side(state, "ref", side,
                                                  use_cache=use_cache, refresh=refresh)
        data[(side, "biased")] = R.prepare_side(state, "biased", side,
                                                use_cache=use_cache, refresh=refresh)
    # manifest row-count cross-check
    for side in SIDES:
        man = checks[side].get("n_rows_manifest")
        if man is not None and int(man) != int(data[(side, "biased")]["meta"]["n"]):
            return {"status": "blocked",
                    "reason": "biased npz rows != manifest qc.n_rows for %s" % side,
                    "inputs": checks}
    g4map = g4_cell_map(state)
    out = {"status": "ok", "label": K.REF_STATES[state]["label"],
           "cell_status_reference": ("G4/T4b per-cell status attached as g4_status; "
                                      "the K6 pipeline is re-run here, not copied"),
           "g4_reference": {"path": os.path.relpath(K.G4_JSON, ROOT).replace(os.sep, "/"),
                            "n_cells": len(g4map)},
           "sides": {}}
    for side in SIDES:
        ref_sd = data[(side, "unbiased")]
        bias_sd = data[(side, "biased")]
        # K5-2 follows the G4 per-cell convention: no extra acceptance or storage
        # cut on the reference.  The biased K4 sample is storage-filtered at
        # generation, so it is a subset of the unbiased phase space; this is the
        # property under test, and cutting the reference to match it would erase
        # the very difference K5 is meant to expose.  In particular, keeping the
        # reference unfiltered preserves the eight Upsilon(1S) G4-ok cells.
        blk_r = R.cell_blocks_side(ref_sd, spec)
        blk_b = R.cell_blocks_side(bias_sd, spec)
        cells = []
        for ie, ip in R.CELLS:
            br = blk_r[(ie, ip)]
            bb = blk_b[(ie, ip)]
            fits = {m: _fit_pair(br, bb, spec, m,
                                 "%s_%s_%s_%s" % (state, side, R._cell_label(ie, ip), m))
                    for m in MODELS}
            cell = {
                "label": R._cell_label(ie, ip), "ieta": int(ie), "ipt": int(ip),
                "abseta": list(C.cell_bounds(ie, ip)[:2]),
                "apt": list(C.cell_bounds(ie, ip)[2:]),
                "n_eff_unbiased": br["ws"]["n_eff"],
                "n_eff_biased": bb["ws"]["n_eff"],
                "sum_w_unbiased": br["ws"]["sum_w"],
                "sum_w_biased": bb["ws"]["sum_w"],
                "fits": fits,
                "status": ("ok" if all(fits[m]["unbiased"].get("converged")
                                       and fits[m]["biased"].get("converged")
                                       for m in MODELS) else "incomplete"),
                "g4_status": g4map.get((ie, ip), {}).get("status"),
                "g4_n_window": g4map.get((ie, ip)),
            }
            cells.append(cell)
        s = summarize_pulls(cells)
        g4ok = [c["label"] for c in cells if c.get("g4_status") == "ok"]
        s["g4_ok_cells"] = g4ok
        s["n_g4_ok_cells"] = len(g4ok)
        s["g4_ok_cells_with_pull"] = [
            c["label"] for c in cells
            if c.get("g4_status") == "ok"
            and any(c["fits"][m]["pull"][k].get("value") is not None
                    for m in MODELS for k in ("mu", "sigma"))]
        out["sides"][side] = {"cells": cells, "summary": s}
    out["summary"] = summarize_state_pulls(out["sides"])
    return out


def summarize_pulls(cells):
    out = {"max_abs_pull": {}, "n_cells_with_pull": {}, "n_cells_abs_pull_ge_3": {},
           "cells_abs_pull_ge_3": {}}
    for m in MODELS:
        for key in ("mu", "sigma"):
            vals = [(c["label"], c["fits"][m]["pull"][key]["value"]) for c in cells
                    if c["fits"][m]["pull"][key].get("value") is not None]
            out["n_cells_with_pull"]["%s_%s" % (m, key)] = len(vals)
            if vals:
                lab, v = max(vals, key=lambda x: abs(x[1]))
                out["max_abs_pull"]["%s_%s" % (m, key)] = {
                    "cell": lab, "pull": float(v), "abs": abs(float(v))}
            else:
                out["max_abs_pull"]["%s_%s" % (m, key)] = None
            big = [(lab, v) for lab, v in vals if abs(v) >= PULL_LIMIT]
            out["n_cells_abs_pull_ge_3"]["%s_%s" % (m, key)] = len(big)
            out["cells_abs_pull_ge_3"]["%s_%s" % (m, key)] = [
                {"cell": lab, "pull": float(v)} for lab, v in sorted(big, key=lambda x: -abs(x[1]))]
    return out


def summarize_state_pulls(sides):
    out = {"max_abs_pull_overall": {}, "n_measured": 0, "n_abs_pull_ge_3": 0,
           "n_categories_measured": 0, "n_categories_abs_pull_ge_3": 0,
           "g4_ok_cells_with_pull": {}, "worst": [],
           "worst_scope": ("one maximum per side/model/quantity category; "
                           "verdict.inconsistencies lists every measured entry")}
    n_entries = 0
    n_entries_ge3 = 0
    for side, sd in sides.items():
        out["g4_ok_cells_with_pull"][side] = sd["summary"].get("g4_ok_cells_with_pull", [])
        for key, val in sd["summary"]["max_abs_pull"].items():
            if val is None:
                continue
            tag = "%s/%s" % (side, key)
            out["max_abs_pull_overall"][tag] = val
            out["n_categories_measured"] += 1
            if val["abs"] >= PULL_LIMIT:
                out["worst"].append({"side": side, "quantity": key, "cell": val["cell"],
                                     "pull": val["pull"]})
        # Count measured per-cell model/quantity pulls, not the category maxima.
        for c in sd.get("cells", []):
            for model in MODELS:
                for key in ("mu", "sigma"):
                    pv = c.get("fits", {}).get(model, {}).get("pull", {}).get(key, {}).get("value")
                    if pv is None:
                        continue
                    n_entries += 1
                    if abs(pv) >= PULL_LIMIT:
                        n_entries_ge3 += 1
    out["worst"].sort(key=lambda x: -abs(x["pull"]))
    out["n_categories_abs_pull_ge_3"] = len(out["worst"])
    out["n_measured"] = n_entries
    out["n_abs_pull_ge_3"] = n_entries_ge3
    vmax = max((v["abs"] for v in out["max_abs_pull_overall"].values()), default=None)
    out["max_abs_pull"] = vmax
    out["consistent"] = bool(vmax is not None and vmax < PULL_LIMIT)
    return out


# --------------------------------------------------------------------------- #
# K5 main
# --------------------------------------------------------------------------- #
def run_k5(states=STATE_ORDER, use_cache=True, refresh=False):
    t0 = time.time()
    out = {
        "task": "T4c K5: cross-check of the K4 biased onia priors against the unbiased T4b priors",
        "generated_at_utc": K.utcnow_iso(),
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4c_k5_run.py",
        "pipeline_order": K.PIPELINE_ORDER,
        "method": {
            "kinematics": {
                "level": ("prior columns before smearing (the bias acts at generation); "
                          "reco-level shapes are covered by K5-2/K6"),
                "region": "onium pT in [3, 8] GeV",
                "storage_filter": ("applied to BOTH samples: both muons pT>2.5 GeV, "
                                   "|eta|<2.5 (K4 storage filter)"),
                "ks": ("weighted two-sample KS: pool both samples, sort once, evaluate the "
                       "normalised cumulative weight of each sample on every pooled value, "
                       "D = max |F1-F2|; p = asymptotic Kolmogorov formula with effective "
                       "sample sizes n_eff=(sum w)^2/sum w^2 (approximate: no exact weighted "
                       "null distribution)"),
                "quantiles": "weighted quantiles at 5/10/25/50/75/90/95 %",
            },
            "peaks": {
                "cells": ("same smear(sample, stub cut B, seed 20261106) + reco acceptance-"
                          "free cell binning + fit as K6; per cell, unbiased (weight=1) vs "
                          "biased (K4 weights)"),
                "pull": "(x_bias - x_unb)/sqrt(err_bias^2 + err_unb^2), x = mu or sigma",
                "gate": "n_eff >= 200 on both sides for a fit (K6 gate)",
                "degeneracy": ("converged fits sitting on a bound (sigma <= 0.0006 or "
                               ">= 0.59 GeV, mu within 0.002 GeV of the fit-window "
                               "edge) or with fit sigma outside [0.2, 5] x the cell's "
                               "weighted sigma68 are degenerate: pull is null with the reason"),
                "models": "A (Gaussian + quadratic bg) and B (Gaussian + linear bg)",
            },
            "verdict_rule": "|pull| < 3 is consistent; disagreements are reported, the bias parameters are not tuned",
        },
        "biased_inputs": {st: R.k4_inputs_ready(st) for st in states},
        "kinematics": {},
        "peaks": {},
        "verdict": {},
    }
    for st in states:
        ready = all(c["exists"] for c in out["biased_inputs"][st].values())
        if not ready:
            out["kinematics"][st] = {"status": "blocked",
                                     "reason": "K4 biased products missing"}
            out["peaks"][st] = {"status": "blocked",
                                "reason": "K4 biased products missing"}
            continue
        log("[%s] K5-1 weighted KS ..." % st)
        out["kinematics"][st] = run_ks_state(st, use_cache=use_cache)
        log("[%s] K5-2 peak comparison ..." % st)
        out["peaks"][st] = run_peaks_state(st, use_cache=use_cache, refresh=refresh)
    out["verdict"] = build_verdict(out)
    out["timing_s"] = round(time.time() - t0, 1)
    return out


def build_verdict(out):
    v = {"kinematics_max_ks": None, "peaks_max_abs_pull": None,
         "n_peaks_abs_pull_ge_3": 0, "inconsistencies": [],
         "consistent": None, "notes": []}
    best = None
    for st, kin in out["kinematics"].items():
        if kin.get("status") == "blocked":
            continue
        for side, sd in kin["sides"].items():
            for var, rec in sd["variables"].items():
                if rec.get("D") is None:
                    continue
                cand = {"state": st, "side": side, "variable": var,
                        "D": rec["D"], "p_value": rec["p_value"],
                        "n_eff_x": rec.get("n_eff_x"), "n_eff_y": rec.get("n_eff_y")}
                if best is None or cand["D"] > best["D"]:
                    best = cand
    v["kinematics_max_ks"] = best
    pmax = None
    for st, pk in out["peaks"].items():
        if pk.get("status") != "ok":
            continue
        s = pk["summary"]
        cand = {"state": st, "max_abs_pull": s["max_abs_pull"],
                "n_measured": s["n_measured"], "n_abs_pull_ge_3": s["n_abs_pull_ge_3"],
                "n_categories_measured": s.get("n_categories_measured"),
                "n_categories_abs_pull_ge_3": s.get("n_categories_abs_pull_ge_3")}
        if None not in (s["max_abs_pull"],):
            if pmax is None or s["max_abs_pull"] > pmax["max_abs_pull"]:
                pmax = cand
        # list every measured |pull| >= 3, not only the summary's top entries
        for side, side_rec in pk.get("sides", {}).items():
            for c in side_rec.get("cells", []):
                for m in ("modelA", "modelB"):
                    for key in ("mu", "sigma"):
                        pull = c.get("fits", {}).get(m, {}).get("pull", {}).get(key, {})
                        pv = pull.get("value")
                        if pv is not None and abs(pv) >= 3.0:
                            v["inconsistencies"].append(
                                {"state": st, "side": side, "quantity": "%s_%s" % (m, key),
                                 "cell": c["label"], "pull": float(pv)})
        v["n_peaks_abs_pull_ge_3"] = len(v["inconsistencies"])
    v["peaks_max_abs_pull"] = pmax
    if pmax is not None:
        # n_peaks_abs_pull_ge_3 counts measured model-quantity pulls, not cells.
        v["consistent"] = bool(v["n_peaks_abs_pull_ge_3"] == 0)
    if not v["inconsistencies"]:
        v["notes"].append("no |pull| >= 3 among the measured cells")
    if v["kinematics_max_ks"] is not None:
        v["notes"].append(
            "largest weighted KS in the onium pT 3-8 GeV region: %s/%s/%s D=%.4f"
            % (v["kinematics_max_ks"]["state"], v["kinematics_max_ks"]["side"],
               v["kinematics_max_ks"]["variable"], v["kinematics_max_ks"]["D"]))
    return v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=",".join(STATE_ORDER))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--variant", default="final", choices=("final", "interim", "smoke"),
                    help="final (default), interim or smoke K4 merge products")
    args = ap.parse_args(argv)
    states = [s for s in args.states.split(",") if s]
    K.set_bias_suffix({"final": "", "interim": "_interim", "smoke": "_smoke"}[args.variant])
    K.ensure_dirs()
    out = run_k5(states, use_cache=not args.no_cache, refresh=args.refresh_cache)
    out["variant"] = args.variant
    ok = [s for s in states if out["peaks"].get(s, {}).get("status") == "ok"]
    if ok:
        out_path = (K5_JSON if args.variant == "final"
                    else os.path.join(K.WORK, "K5_%s.json" % args.variant))
        K.write_json(out_path, out)
        log("wrote %s (%d/%d states ready)" % (out_path, len(ok), len(states)))
    else:
        K.write_json(os.path.join(K.WORK, "K5_blocked.json"), out)
        log("K4 products not ready; wrote work/t4c_k56_work/K5_blocked.json")
    v = out["verdict"]
    log("K5 verdict: ks_max=%s pull_max=%s inconsistent=%d" %
        (json.dumps(v["kinematics_max_ks"])[:160],
         json.dumps(v["peaks_max_abs_pull"])[:160], v["n_peaks_abs_pull_ge_3"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())