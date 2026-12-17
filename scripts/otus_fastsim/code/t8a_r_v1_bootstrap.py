#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T8a-r V1: complete the T4c K5 79-cell biased-side weighted bootstrap and
recompute the K5-2 peak pulls under the three conventions requested by
task_book/OTUS_FASTSIM_T8a-r_RERUN_FOR_DEEPSEEK_2026-11-07.md section V1:

  original    : T4c K5-2 convention, no reference-side storage cut, fit error
  filter_only : K4 storage cut applied to the unbiased references, fit error
                ("only change 1")
  both        : K4 storage cut + biased-side weighted-bootstrap error
                ("change 1 + change 2")

The bootstrap is the U1 estimator unchanged (event-level weighted bootstrap,
Poisson(1) multipliers, 200 resamples, seed 20261107, per-cell SeedSequence
[20261107, state_id, side_id, 100*ieta+ipt]), evaluated for the 79 cells of
T4c K5.  Per task rule: a cell whose 200-resample run exceeds 30 min of wall
clock is killed and re-run with 100 resamples (noted in the output).

Report only: nothing is modified.  All inputs (T4c cache, priors, K5 JSON,
U1 JSON) are read only.  Writes: this script, work/u1_tmp/v1/**, and
verify/T8a-r/V1_k5_bootstrap.json.

usage:
  py -3.10 code/t8a_r_v1_bootstrap.py --plan
  py -3.10 code/t8a_r_v1_bootstrap.py --run [--workers 6] [--out ...]
  py -3.10 code/t8a_r_v1_bootstrap.py --cell STATE SIDE IETA IPT REPS OUT  (internal)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(ROOT, "repo", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import t8a_u1_k5_recheck as U      # noqa: E402  (U1 module reused unchanged)
import t4c_k6_common as K          # noqa: E402
import t4c_k6_run as R             # noqa: E402

STATE_ORDER = U.STATE_ORDER
MODELS = U.MODELS
SIDES = U.SIDES
CELLS = U.CELLS
PULL_LIMIT = U.PULL_LIMIT
P_TWO_SIDED_3SIGMA = U.P_TWO_SIDED_3SIGMA
SEED_BOOT = U.SEED_BOOT
N_REPS = U.N_BOOT                  # 200
REPRO_TOL = U.REPRO_TOL
K5_JSON = U.K5_JSON

CELL_TIMEOUT_S = 1800.0            # task rule: per-cell 30 min wall
TIMEOUT_REPS = 100                 # task rule: fall back to 100 resamples
DEFAULT_WORKERS = 6                # R6: <=12 concurrent python procs on the box

V1_DIR = os.path.join(ROOT, "work", "u1_tmp", "v1")
CELLS_DIR = os.path.join(V1_DIR, "cells")
LOGS_DIR = os.path.join(V1_DIR, "logs")
PLAN_JSON = os.path.join(V1_DIR, "plan.json")
OUT_JSON = os.path.join(ROOT, "verify", "T8a-r", "V1_k5_bootstrap.json")

# the three requested conventions (entries kept in the JSON) + two sensitivity
# checks (counts only)
VARIANT_DEFS = [
    ("original", "none", "fit",
     "original T4c K5-2 convention: no reference-side storage cut, biased-side "
     "error = fit covariance error (the 22-pull reference)"),
    ("filter_only", "all", "fit",
     "only change 1: the K4 storage cut (both final muons pT>2.5 GeV, |eta|<2.5) "
     "applied to every unbiased reference, biased-side error = fit error"),
    ("both", "all", "bootstrap",
     "change 1 + change 2: K4 storage cut on the unbiased references AND "
     "biased-side error = std of the 200-resample weighted bootstrap"),
]
SENSITIVITY_DEFS = [
    ("filter_fsr", "fsr_only", "fit",
     "sensitivity: storage cut applied only to the fsr_v1 (FSR) reference, "
     "biased-side error = fit error (literal reading of 'fsr_v1 side')"),
    ("bootstrap_only", "none", "bootstrap",
     "sensitivity: no reference cut, biased-side error = weighted bootstrap"),
]

REF_MODE_DEFS = {
    "none": "no reference-side storage cut (T4c K5-2 convention)",
    "all": ("K4 storage cut (both final muons pT>2.5, |eta|<2.5) applied to every "
            "unbiased reference (no-FSR zprior reference and fsr_v1 FSR reference)"),
    "fsr_only": ("K4 storage cut applied only to the fsr_v1 (FSR) reference; the "
                 "no-FSR zprior reference is left uncut"),
}
ERR_MODE_DEFS = {
    "fit": "biased-side error = fit covariance error (T4c K5-2 convention)",
    "bootstrap": ("biased-side error = std(ddof=1) of the refitted mu/sigma over "
                  "the weighted bootstrap resamples (Poisson(1) multipliers, "
                  "seed 20261107)"),
}

SCOPES = U.SCOPES


def log(msg):
    print(str(msg), flush=True)


def rel(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dirs():
    for d in (V1_DIR, CELLS_DIR, LOGS_DIR):
        os.makedirs(d, exist_ok=True)


def cell_label(cell):
    st, side, ie, ip = cell
    return "%s/%s/%s" % (st, side, R._cell_label(ie, ip))


def cell_out_path(st, side, ie, ip, reps):
    return os.path.join(CELLS_DIR, "%s_%s_%s_r%d.json"
                        % (st, side, R._cell_label(ie, ip), reps))


def result_ok(path, reps):
    if not os.path.isfile(path):
        return False
    try:
        d = K.read_json(path)
    except Exception:
        return False
    if int(d.get("reps", -1)) != int(reps):
        return False
    if not d.get("summary") or not d.get("draws"):
        return False
    return all(m in d["summary"] for m in MODELS)


# --------------------------------------------------------------------------- #
# 79-cell plan: same selection as U1 (any biased-side model fit converged)
# --------------------------------------------------------------------------- #
def build_plan(states=STATE_ORDER):
    t0 = time.time()
    cells = []
    for st in states:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            sdb, meta = U.load_cached(st, "biased", side)
            cmap = R.cell_index_map(sdb)
            for c, (ie, ip) in enumerate(CELLS):
                idx = cmap[c]
                v = sdb["m_reco"][idx]
                w = sdb["w"][idx]
                h, sw2 = K.hist_w(v, w, spec)
                ws = K.window_stats(h, sw2, spec)
                blk = {"h": h, "ws": ws, "n": int(idx.size),
                       "m_ref": R._mass_ref_w(sdb, idx, spec)}
                fits = {m: U.fit_block(blk, spec, m, "v1_plan") for m in MODELS}
                if not any(f.get("converged") for f in fits.values()):
                    continue
                entropy = [SEED_BOOT, STATE_ORDER.index(st), SIDES.index(side),
                           100 * int(ie) + int(ip)]
                cells.append({
                    "state": st, "side": side, "ieta": int(ie), "ipt": int(ip),
                    "cell": R._cell_label(ie, ip),
                    "n_events": int(idx.size),
                    "n_eff": float(ws["n_eff"]), "sum_w": float(ws["sum_w"]),
                    "models_converged": [m for m in MODELS
                                         if fits[m].get("converged")],
                    "entropy": entropy,
                })
            log("  plan [%s/%s] done (%d cells so far)" % (st, side, len(cells)))
    plan = {
        "generated_at_utc": K.utcnow_iso(),
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r_v1_bootstrap.py",
        "seed": SEED_BOOT,
        "n_reps_default": N_REPS,
        "selection": ("cells of T4c K5 with at least one converged biased-side "
                      "model fit (identical to U1's bootstrap task list)"),
        "n_cells": len(cells),
        "cells": cells,
        "runtime_s": round(time.time() - t0, 2),
    }
    log("plan: %d cell(s) in %.1f s" % (len(cells), plan["runtime_s"]))
    return plan


# --------------------------------------------------------------------------- #
# one-cell worker (spawned as a subprocess by the driver)
# --------------------------------------------------------------------------- #
def run_cell(st, side, ie, ip, reps, outfile):
    t0 = time.time()
    spec = K.REF_STATES[st]["region"]
    sdb, meta = U.load_cached(st, "biased", side)
    cmap = R.cell_index_map(sdb)
    c = CELLS.index((ie, ip))
    idx = cmap[c]
    v = sdb["m_reco"][idx]
    w = sdb["w"][idx]
    h, sw2 = K.hist_w(v, w, spec)
    ws = K.window_stats(h, sw2, spec)
    entropy = [SEED_BOOT, STATE_ORDER.index(st), SIDES.index(side),
               100 * int(ie) + int(ip)]
    t_fit = time.time()
    acc, bmeta = U.bootstrap_errors_arrays(
        v, w, spec, reps, np.random.SeedSequence(entropy))
    res = {
        "state": st, "side": side, "cell": R._cell_label(ie, ip),
        "ieta": int(ie), "ipt": int(ip),
        "reps": int(reps), "seed": SEED_BOOT, "entropy": entropy,
        "n_events": int(bmeta["n_events"]),
        "n_eff": float(ws["n_eff"]), "sum_w": float(ws["sum_w"]),
        "n_window": None,
        "elapsed_s": round(time.time() - t0, 3),
        "bootstrap_s": round(time.time() - t_fit, 3),
        "draws": {}, "summary": {},
    }
    for m in MODELS:
        res["draws"][m] = {
            "mu": [float(x) for x in acc[m]["mu"]],
            "sigma": [float(x) for x in acc[m]["sigma"]],
            "n_invalid": int(acc[m]["n_invalid"]),
            "n_degenerate": int(acc[m]["n_degenerate"]),
        }
        res["summary"][m] = U.summarize_bootstrap(acc, m)
    U.write_json(outfile, res)
    log("cell %s reps=%d n=%d done in %.1f s -> %s"
        % (cell_label((st, side, ie, ip)), reps, res["n_events"],
           res["elapsed_s"], outfile))
    return res
# --------------------------------------------------------------------------- #
# parallel driver: one subprocess per cell, 200 resamples, 30 min per-cell cap
# --------------------------------------------------------------------------- #
def _spawn(cell, reps, tag=""):
    st, side, ie, ip = cell
    label = R._cell_label(ie, ip)
    out = cell_out_path(st, side, ie, ip, reps)
    logp = os.path.join(LOGS_DIR, "%s_%s_%s_r%d%s.log" % (st, side, label, reps, tag))
    fh = open(logp, "wb")
    cmd = [sys.executable, "-u", os.path.abspath(__file__), "--cell",
           st, side, str(ie), str(ip), str(reps), out]
    proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh,
                            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    return {"cell": cell, "reps": reps, "out": out, "log": logp,
            "proc": proc, "fh": fh, "t0": time.time(), "tag": tag}


def run_bootstrap(plan, workers=DEFAULT_WORKERS):
    t_start = time.time()
    cells = [(c["state"], c["side"], c["ieta"], c["ipt"]) for c in plan["cells"]]
    pending = []          # [cell, reps]
    attempts = {}
    failures, timeouts = [], []
    for cell in cells:
        if result_ok(cell_out_path(cell[0], cell[1], cell[2], cell[3], N_REPS), N_REPS):
            continue
        pending.append([cell, N_REPS])
    n_done_before = len(cells) - len(pending)
    log("[bootstrap] %d cell(s) total, %d already done, %d pending, %d workers"
        % (len(cells), n_done_before, len(pending), workers))
    active = []
    while pending or active:
        while pending and len(active) < workers:
            cell, reps = pending.pop(0)
            a = _spawn(cell, reps)
            akey = (cell, reps)
            a["attempt"] = attempts.get(akey, 0) + 1
            attempts[akey] = a["attempt"]
            active.append(a)
        time.sleep(2.0)
        now = time.time()
        for a in list(active):
            cell, reps = a["cell"], a["reps"]
            label = cell_label(cell)
            rc = a["proc"].poll()
            if rc is not None:
                a["fh"].close()
                wall = now - a["t0"]
                ok = (rc == 0) and result_ok(a["out"], reps)
                active.remove(a)
                if ok:
                    log("[bootstrap] %s reps=%d done in %.1f s" % (label, reps, wall))
                else:
                    log("[bootstrap] %s reps=%d FAILED rc=%s wall=%.0f s log=%s"
                        % (label, reps, rc, wall, rel(a["log"])))
                    if a["attempt"] < 2:
                        pending.append([cell, reps])
                    else:
                        failures.append({
                            "state": cell[0], "side": cell[1],
                            "cell": R._cell_label(cell[2], cell[3]),
                            "reps": reps, "returncode": rc,
                            "log": rel(a["log"])})
                continue
            if reps == N_REPS and (now - a["t0"]) > CELL_TIMEOUT_S:
                proc = a["proc"]
                try:
                    proc.kill()
                    proc.wait(timeout=30)
                except Exception:
                    pass
                try:
                    a["fh"].close()
                except Exception:
                    pass
                wall = now - a["t0"]
                active.remove(a)
                timeouts.append({
                    "state": cell[0], "side": cell[1],
                    "cell": R._cell_label(cell[2], cell[3]),
                    "reps_attempted": N_REPS, "wall_s": round(wall, 1),
                    "action": "killed, re-run with %d resamples" % TIMEOUT_REPS})
                log("[bootstrap] %s exceeded %.0f s (wall %.0f s), killed; "
                    "re-run with %d resamples" % (label, CELL_TIMEOUT_S, wall,
                                                  TIMEOUT_REPS))
                pending.insert(0, [cell, TIMEOUT_REPS])
    elapsed = time.time() - t_start
    results = {}
    for cell in cells:
        p200 = cell_out_path(cell[0], cell[1], cell[2], cell[3], N_REPS)
        p100 = cell_out_path(cell[0], cell[1], cell[2], cell[3], TIMEOUT_REPS)
        if result_ok(p200, N_REPS):
            results[cell] = {"reps_used": N_REPS, "path": rel(p200),
                             "timed_out_200": False}
        elif result_ok(p100, TIMEOUT_REPS):
            results[cell] = {"reps_used": TIMEOUT_REPS, "path": rel(p100),
                             "timed_out_200": True}
        else:
            results[cell] = None
    log("[bootstrap] finished in %.0f s: %d/%d cell(s) with result, %d failure(s), "
        "%d 100-rep fallback(s)"
        % (elapsed, sum(1 for v in results.values() if v), len(cells),
           len(failures), sum(1 for v in results.values()
                              if v and v.get("timed_out_200"))))
    return {"cells": results, "timeouts": timeouts, "failures": failures,
            "wall_s": round(elapsed, 1), "workers": workers}


def load_boot_results(cell_results):
    boot, meta = {}, {}
    for cell, info in cell_results.items():
        if not info:
            continue
        d = K.read_json(os.path.join(ROOT, info["path"]))
        boot[cell] = {}
        for m in MODELS:
            boot[cell][m] = {
                "mu": d["draws"][m]["mu"],
                "sigma": d["draws"][m]["sigma"],
                "n_invalid": d["draws"][m]["n_invalid"],
                "n_degenerate": d["draws"][m]["n_degenerate"]}
        meta[cell] = dict(info)
        meta[cell].update({
            "elapsed_s": d.get("elapsed_s"),
            "bootstrap_s": d.get("bootstrap_s"),
            "n_events": d.get("n_events"),
            "n_eff": d.get("n_eff"), "sum_w": d.get("sum_w"),
            "summary": d.get("summary")})
    return boot, meta


# --------------------------------------------------------------------------- #
# recompute the three pull conventions from the same T4c cache + bootstrap
# --------------------------------------------------------------------------- #
def compute_variants(boot):
    t0 = time.time()
    comp = {
        "inputs": {"priors": {}, "cache": {}, "t4c_k5_json": None},
        "variants": {}, "sensitivity": {}, "headline": {},
        "reproduction": {}, "common_measured_set": {},
        "original_22_survival": {}, "notes": [],
    }
    sd, genmask = {}, {}
    for st in STATE_ORDER:
        for side in SIDES:
            for kind in ("ref", "biased"):
                key = (st, kind, side)
                s, meta = U.load_cached(st, kind, side)
                m, info = U.prior_gen_columns(st, kind, side)
                if s["m_reco"].size != m.size:
                    raise ValueError("row mismatch %s: cache %d vs prior %d"
                                     % (key, s["m_reco"].size, m.size))
                sd[key] = s
                genmask[key] = m
                comp["inputs"]["priors"]["%s_%s_%s" % key] = info
                comp["inputs"]["cache"]["%s_%s_%s" % key] = U.verify_cache_meta(
                    meta, st, kind, side)
                if kind == "biased" and info["n_storage_removed"] != 0:
                    comp["notes"].append(
                        "biased %s/%s has %d row(s) failing the K4 storage cut "
                        "(unexpected)" % (st, side, info["n_storage_removed"]))
    comp["inputs"]["t4c_k5_json"] = {
        "path": rel(K5_JSON), "sha256": sha256(K5_JSON),
        "exists": os.path.isfile(K5_JSON)}
    log("compute_variants: inputs loaded")

    blocks = {}
    for st in STATE_ORDER:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            m = genmask[(st, "ref", side)]
            for mode, use in (("none", False), ("all", True),
                              ("fsr_only", side == "FSR")):
                blocks[(st, side, mode)] = U.cell_blocks(
                    sd[(st, "ref", side)], spec, m if use else None)
            blocks[(st, side, "biased")] = U.cell_blocks(
                sd[(st, "biased", side)], spec)
    log("compute_variants: blocks done")

    fits_ref, fits_bias = {}, {}
    for st in STATE_ORDER:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            for mode in ("none", "all", "fsr_only"):
                for ie, ip in CELLS:
                    for model in MODELS:
                        tag = "v1_%s_%s_%s_%s_%s" % (
                            st, side, R._cell_label(ie, ip), model, mode)
                        fits_ref[(st, side, mode, ie, ip, model)] = U.fit_block(
                            blocks[(st, side, mode)][(ie, ip)], spec, model, tag)
            for ie, ip in CELLS:
                for model in MODELS:
                    tag = "v1_%s_%s_%s_%s_biased" % (
                        st, side, R._cell_label(ie, ip), model)
                    fits_bias[(st, side, ie, ip, model)] = U.fit_block(
                        blocks[(st, side, "biased")][(ie, ip)], spec, model, tag)
    log("compute_variants: fits done")

    def build_records(ref_mode, err_mode):
        recs = []
        for st in STATE_ORDER:
            for side in SIDES:
                for ie, ip in CELLS:
                    frag_b = blocks[(st, side, "biased")][(ie, ip)]
                    frag_r = blocks[(st, side, ref_mode)][(ie, ip)]
                    for model in MODELS:
                        fr = fits_ref[(st, side, ref_mode, ie, ip, model)]
                        fb = fits_bias[(st, side, ie, ip, model)]
                        err_override = None
                        if err_mode == "bootstrap":
                            b = boot.get((st, side, ie, ip))
                            if b is not None:
                                err_override = U.summarize_bootstrap(b, model)
                            else:
                                err_override = {
                                    "mu_err": None, "sigma_err": None,
                                    "n_valid": 0, "n_degenerate": 0,
                                    "n_invalid": 0,
                                    "reason": "no bootstrap result for this cell"}
                        for key in ("mu", "sigma"):
                            rec = U.pull_entry(st, side, ie, ip, model, key,
                                               fr, fb, frag_b,
                                               err_override=err_override)
                            rec["ref_mask"] = ref_mode
                            rec["err_mode"] = err_mode
                            rec["n_eff_ref"] = frag_r["ws"]["n_eff"]
                            rec["n_eff_bias"] = frag_b["ws"]["n_eff"]
                            if err_mode == "bootstrap" and err_override is not None:
                                rec["bootstrap"] = {
                                    k: err_override.get(k) for k in
                                    ("n_valid", "n_degenerate", "n_invalid",
                                     "mu_err", "sigma_err")}
                            recs.append(rec)
        return recs

    records_by_variant = {}
    for vname, ref_mode, err_mode, _desc in VARIANT_DEFS + SENSITIVITY_DEFS:
        recs = build_records(ref_mode, err_mode)
        for r in recs:
            r["variant"] = vname
        records_by_variant[vname] = recs
        log("variant %-14s n_measured=%d n_abs_pull_ge_3=%d"
            % (vname, sum(1 for r in recs if U.counted(r)),
               sum(1 for r in recs if U.ge3(r))))

    # ---------------- T4c K5 reference entries ----------------
    k5 = K.read_json(K5_JSON)
    k5_entries = []
    for st in STATE_ORDER:
        pk = (k5.get("peaks") or {}).get(st) or {}
        if pk.get("status") != "ok":
            comp["notes"].append("T4c K5 JSON has no ok peaks block for %s" % st)
            continue
        for side, srec in (pk.get("sides") or {}).items():
            for c in srec.get("cells") or []:
                for model in MODELS:
                    for key in ("mu", "sigma"):
                        pl = (((c.get("fits") or {}).get(model) or {})
                              .get("pull") or {}).get(key) or {}
                        if pl.get("value") is None:
                            continue
                        k5_entries.append({
                            "state": st, "side": side, "cell": c.get("label"),
                            "model": model, "quantity": key,
                            "pull": float(pl["value"]),
                            "x_ref": pl.get("x_unbiased"),
                            "x_bias": pl.get("x_biased"),
                            "err_ref": pl.get("err_unbiased"),
                            "err_bias": pl.get("err_biased")})

    def bkey(r):
        return (r["state"], r["side"], r["cell"], r["model"], r["quantity"])

    # ---------------- reproduction of the K5 JSON by 'original' ----------------
    base_entries = records_by_variant["original"]
    base_by_key = {bkey(r): r for r in base_entries}
    matched, diffs = 0, []
    for e in k5_entries:
        r = base_by_key.get((e["state"], e["side"], e["cell"], e["model"],
                             e["quantity"]))
        if r is None or r.get("pull") is None:
            diffs.append({"entry": e, "status": "missing in rerun"})
            continue
        matched += 1
        d = abs(float(r["pull"]) - float(e["pull"]))
        if d > 1e-9:
            diffs.append({"entry": e, "status": "value_mismatch",
                          "rerun_pull": r["pull"], "abs_diff": d})
    n_ge3_k5 = sum(1 for e in k5_entries if abs(e["pull"]) >= PULL_LIMIT)
    n_ge3_base = sum(1 for r in base_entries if U.ge3(r))
    set_k5 = {(e["state"], e["side"], e["cell"], e["model"], e["quantity"])
              for e in k5_entries if abs(e["pull"]) >= PULL_LIMIT}
    set_base = {bkey(r) for r in base_entries if U.ge3(r)}
    classification_identical = bool(set_k5 == set_base)
    diff_vals = [d["abs_diff"] for d in diffs if "abs_diff" in d]
    comp["reproduction"] = {
        "reference": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json -> "
                      "verdict.n_peaks_abs_pull_ge_3 and "
                      "peaks.<state>.sides.<side>.cells[].fits.<model>.pull."
                      "<quantity>.value"),
        "t4c_k5_n_measured": len(k5_entries),
        "t4c_k5_n_abs_pull_ge_3": n_ge3_k5,
        "t4c_k5_n_by_state": {
            st: {"n_measured": sum(1 for e in k5_entries if e["state"] == st),
                 "n_abs_pull_ge_3": sum(1 for e in k5_entries
                                        if e["state"] == st
                                        and abs(e["pull"]) >= PULL_LIMIT)}
            for st in STATE_ORDER},
        "rerun_original_n_measured": sum(1 for r in base_entries if U.counted(r)),
        "rerun_original_n_abs_pull_ge_3": n_ge3_base,
        "rerun_original_n_by_state": {
            st: {"n_measured": sum(1 for r in base_entries
                                   if r["state"] == st and U.counted(r)),
                 "n_abs_pull_ge_3": sum(1 for r in base_entries
                                        if r["state"] == st and U.ge3(r))}
            for st in STATE_ORDER},
        "n_entries_matched": matched,
        "max_abs_pull_diff": (max(diff_vals) if diff_vals else None),
        "reproduction_tolerance": REPRO_TOL,
        "n_mismatches_beyond_tolerance": sum(
            1 for d in diffs if d.get("abs_diff", 0.0) > REPRO_TOL),
        "mismatch_examples": diffs[:10],
        "classification_identical": classification_identical,
        "n_abs_pull_ge_3_missing_vs_extra": {
            "missing": sorted(set_k5 - set_base),
            "extra": sorted(set_base - set_k5)},
        "reproduced": bool(matched == len(k5_entries)
                           and n_ge3_base == n_ge3_k5
                           and classification_identical),
    }
    log("reproduction: matched=%d/%d n_ge3=%d (T4c %d) max|diff|=%s "
        "beyond_tol=%d classification_identical=%s"
        % (matched, len(k5_entries), n_ge3_base, n_ge3_k5,
           comp["reproduction"]["max_abs_pull_diff"],
           comp["reproduction"]["n_mismatches_beyond_tolerance"],
           classification_identical))

    # ---------------- test counts of the K5 reference ----------------
    ipt_of = lambda label: U.CELL_BY_LABEL.get(label, (0, 9))[1]
    n_tests_scope = {
        "all_states": len(k5_entries),
        "jpsi_psi2s": sum(1 for e in k5_entries
                          if e["state"] in ("jpsi", "psi2s")),
        "jpsi_psi2s_ipt0": sum(1 for e in k5_entries
                               if e["state"] in ("jpsi", "psi2s")
                               and ipt_of(e["cell"]) == 0),
        "jpsi_psi2s_ipt_le1": sum(1 for e in k5_entries
                                  if e["state"] in ("jpsi", "psi2s")
                                  and ipt_of(e["cell"]) <= 1),
    }

    def summarize_variant(vname, ref_mode, err_mode, desc, with_entries):
        recs = records_by_variant[vname]
        v = {
            "definition": desc,
            "ref_mask_mode": ref_mode,
            "err_mode": err_mode,
            "ref_mask_definition": REF_MODE_DEFS[ref_mode],
            "err_definition": ERR_MODE_DEFS[err_mode],
            "n_measured": sum(1 for r in recs if U.counted(r)),
            "n_abs_pull_ge_3": sum(1 for r in recs if U.ge3(r)),
            "n_by_state": {
                st: {"n_measured": sum(1 for r in recs
                                       if r["state"] == st and U.counted(r)),
                     "n_abs_pull_ge_3": sum(1 for r in recs
                                            if r["state"] == st and U.ge3(r))}
                for st in STATE_ORDER},
            "by_scope": {},
        }
        for scope in SCOPES:
            s = U.summarize(recs, scope, n_tests_scope[scope])
            s["expected_0.27pct_x_n_measured_this_variant"] = (
                float(P_TWO_SIDED_3SIGMA * s["n_measured"])
                if s["n_measured"] else None)
            s["n_tests_k5_reference"] = n_tests_scope[scope]
            s["expected_0.27pct_x_k5_reference_n_tests"] = float(
                P_TWO_SIDED_3SIGMA * n_tests_scope[scope])
            v["by_scope"][scope] = s
        if with_entries:
            v["entries"] = recs
        return v

    for vname, ref_mode, err_mode, desc in VARIANT_DEFS:
        comp["variants"][vname] = summarize_variant(
            vname, ref_mode, err_mode, desc, True)
    for vname, ref_mode, err_mode, desc in SENSITIVITY_DEFS:
        comp["sensitivity"][vname] = summarize_variant(
            vname, ref_mode, err_mode, desc, False)

    # ---------------- common measured set (like-for-like) ----------------
    core = ["original", "filter_only", "both"]
    common_keys = None
    for vname in core:
        ks = {bkey(r) for r in records_by_variant[vname] if U.counted(r)}
        common_keys = ks if common_keys is None else (common_keys & ks)
    common_keys = common_keys or set()
    comp["common_measured_set"] = {
        "variants": core, "n_entries": len(common_keys),
        "counts": {}, "by_scope": {}}
    for vname in core:
        recs = [r for r in records_by_variant[vname] if bkey(r) in common_keys]
        comp["common_measured_set"]["counts"][vname] = {
            "n_measured": len(recs),
            "n_abs_pull_ge_3": sum(1 for r in recs if U.ge3(r))}
        for scope in SCOPES:
            s = U.summarize(recs, scope)
            comp["common_measured_set"]["by_scope"].setdefault(
                scope, {})[vname] = {
                    "n_measured": s["n_measured"],
                    "n_abs_pull_ge_3": s["n_abs_pull_ge_3"]}

    # ---------------- survival of the original 22 pulls ----------------
    k5_22 = [e for e in k5_entries if abs(e["pull"]) >= PULL_LIMIT]
    surv = {"n_original": len(k5_22), "by_variant": {}}
    for vname in core + ["filter_fsr", "bootstrap_only"]:
        byk = {bkey(r): r for r in records_by_variant[vname]}
        still_meas, still_ge3, lost = 0, 0, []
        for e in k5_22:
            r = byk.get((e["state"], e["side"], e["cell"], e["model"],
                         e["quantity"]))
            if r is None or not U.counted(r):
                lost.append({
                    "state": e["state"], "side": e["side"], "cell": e["cell"],
                    "model": e["model"], "quantity": e["quantity"],
                    "t4c_pull": e["pull"],
                    "reason": (r or {}).get("reason") or "not evaluated"})
                continue
            still_meas += 1
            if abs(r["pull"]) >= PULL_LIMIT:
                still_ge3 += 1
        surv["by_variant"][vname] = {
            "n_original_measured": still_meas,
            "n_original_still_abs_pull_ge_3": still_ge3,
            "n_original_lost_unmeasured": len(lost),
            "lost_entries": lost}
    comp["original_22_survival"] = surv

    # ---------------- headline (the three requested conventions) ----------------
    def requested(vname):
        v = comp["variants"][vname]
        return {scope: {
            "n_measured": v["by_scope"][scope]["n_measured"],
            "n_abs_pull_ge_3": v["by_scope"][scope]["n_abs_pull_ge_3"],
            "expected_0.27pct_x_n_measured":
                v["by_scope"][scope]["expected_0.27pct_x_n_measured_this_variant"],
            "n_tests_k5_reference": v["by_scope"][scope]["n_tests_k5_reference"],
            "expected_0.27pct_x_k5_reference":
                v["by_scope"][scope]["expected_0.27pct_x_k5_reference_n_tests"],
        } for scope in SCOPES}

    comp["headline"] = {
        "requested_three_conventions": {
            "original": requested("original"),
            "filter_only": requested("filter_only"),
            "both": requested("both")},
        "sensitivity": {
            vname: {"n_measured": comp["sensitivity"][vname]["n_measured"],
                    "n_abs_pull_ge_3":
                        comp["sensitivity"][vname]["n_abs_pull_ge_3"]}
            for vname in ("filter_fsr", "bootstrap_only")},
        "p_two_sided_3sigma": P_TWO_SIDED_3SIGMA,
        "expected_rule": ("0.27% x n_tests = 0.0026997960632602113 x n_tests "
                          "(two-sided 3 sigma normal tail); both the variant's own "
                          "measured-entry count and the fixed T4c K5 reference test "
                          "count are reported"),
        "common_measured_set_n": comp["common_measured_set"]["n_entries"],
    }

    comp["notes"].append(
        "report only: no rule, window, gate, estimator or input was modified; "
        "the T4c K5 JSON is used only as a reproduction reference")
    comp["notes"].append(
        "the bootstrap estimator is U1's unchanged function "
        "t8a_u1_k5_recheck.bootstrap_errors_arrays (Poisson(1) multipliers, "
        "SeedSequence([20261107, state_id, side_id, 100*ieta+ipt])); the only new "
        "machinery is the per-cell subprocess driver and the 30-minute fallback")
    comp["runtime_s"] = round(time.time() - t0, 1)
    return comp


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--cell", nargs=6,
                    metavar=("STATE", "SIDE", "IETA", "IPT", "REPS", "OUT"))
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    ap.add_argument("--out", default=OUT_JSON)
    args = ap.parse_args(argv)

    if args.cell:
        st, side, ie, ip, reps, out = args.cell
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        run_cell(st, side, int(ie), int(ip), int(reps), out)
        return 0

    ensure_dirs()
    if args.plan:
        plan = build_plan()
        U.write_json(PLAN_JSON, plan)
        log("plan written: %s (%d cells)" % (rel(PLAN_JSON), plan["n_cells"]))
        return 0

    if not args.run:
        ap.print_help()
        return 2

    t_driver = time.time()
    plan = build_plan()
    U.write_json(PLAN_JSON, plan)
    log("plan: %d cell(s) -> %s" % (plan["n_cells"], rel(PLAN_JSON)))
    if plan["n_cells"] != 79:
        log("NOTE: task book states 79 cells; this plan has %d" % plan["n_cells"])

    boot_run = run_bootstrap(plan, args.workers)
    boot, cell_meta = load_boot_results(boot_run["cells"])
    log("bootstrap results loaded: %d cell(s)" % len(boot))

    comp = compute_variants(boot)

    missing = [cell_label(c) for c, info in boot_run["cells"].items()
               if info is None]
    cells_out = []
    for c in plan["cells"]:
        cell = (c["state"], c["side"], c["ieta"], c["ipt"])
        m = cell_meta.get(cell) or {}
        cells_out.append({
            "state": c["state"], "side": c["side"], "cell": c["cell"],
            "n_events": c["n_events"], "n_eff": c["n_eff"],
            "sum_w": c["sum_w"],
            "models_converged": c["models_converged"],
            "entropy": c["entropy"],
            "reps_used": m.get("reps_used"),
            "timed_out_200": m.get("timed_out_200"),
            "elapsed_s": m.get("elapsed_s"),
            "result_path": m.get("path"),
            "summary": m.get("summary"),
        })

    final = {
        "task": ("T8a-r V1: complete the bootstrap of the 79 T4c K5 cells "
                 "(200 resamples, seed 20261107) and recompute the K5-2 peak "
                 "pulls under the original convention, change 1 only (reference "
                 "storage cut) and change 1 + change 2 (storage cut + bootstrap "
                 "error). Report only."),
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r_v1_bootstrap.py",
        "generated_at_utc": K.utcnow_iso(),
        "report_only": True,
        "status": ("complete" if not missing else "complete_with_missing_cells"),
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "root": ROOT,
            "seed_bootstrap": SEED_BOOT,
            "n_reps_default": N_REPS,
            "workers": args.workers,
        },
        "method": {
            "pipeline": ("T4c cache arrays from t4c_k6_run.prepare_side: smear "
                         "(otus_fastsim.api.sample, stub cut B, seed 20261106) of "
                         "the prior muons; cells = RECO abseta=0.5(|eta1|+|eta2|), "
                         "apt=0.5(pt1+pt2) clipped to the T4c/G4 grid (the K5-2 "
                         "convention keeps out-of-grid events in the edge cells, "
                         "exactly like T4c)"),
            "fit": ("t4c_k6_common.fit_w unchanged: modelA = t4_anchorfit.fit_hist "
                    "(Gaussian + quadratic background), modelB = Gaussian + linear "
                    "background; n_eff>=200 gate; sum(w)<500 low-statistics copies; "
                    "the T4c degeneracy screen is kept as is"),
            "pull": ("(x_bias - x_ref)/sqrt(err_bias_used^2 + err_ref^2), "
                     "x = mu or sigma; err_ref is the fit error on the (optionally "
                     "storage-cut) unbiased reference"),
            "change_1_storage_selection": {
                "definition": ("code/t4c_onia_bias_gen.cc: both final muons "
                               "pT>2.5 GeV, |eta|<2.5, applied at generation "
                               "(generator-level muons)"),
                "implementation": ("applied to the generator-level muon columns "
                                   "(pt1, eta1, pt2, eta2) of the unbiased prior "
                                   "npz before smearing; the cached smeared arrays "
                                   "are row-aligned with the priors, so masking "
                                   "rows is identical to masking before smearing"),
                "scope_modes": REF_MODE_DEFS,
                "biased_side_check": ("the same mask removes 0 rows from the "
                                      "biased products"),
            },
            "change_2_error": {
                "bootstrap": ("event-level weighted bootstrap of the biased side: "
                              "each event weight multiplied by a Poisson(1) "
                              "multiplier, 200 resamples (100 only for a cell that "
                              "exceeds the 30 min per-cell wall cap), RNG seed "
                              "20261107 with a per-cell SeedSequence, "
                              "std(ddof=1) of the refitted mu/sigma over valid "
                              "resamples; exactly the U1 estimator"),
                "per_cell_timeout_s": CELL_TIMEOUT_S,
                "fallback_reps": TIMEOUT_REPS,
            },
            "expected_count_rule": ("0.27% x n_tests = 0.0026997960632602113 x "
                                    "n_tests (two-sided 3 sigma normal tail)"),
            "limits": ("descriptive only: no rule, window, gate or bias parameter "
                       "is modified; no events are generated; the T4c K5 JSON is "
                       "used only as a reproduction reference"),
        },
        "inputs": comp["inputs"],
        "bootstrap": {
            "selection": plan["selection"],
            "n_cells_requested": len(plan["cells"]),
            "n_cells_completed": len(boot),
            "n_cells_missing": len(missing),
            "missing_cells": missing,
            "n_reps_default": N_REPS,
            "seed": SEED_BOOT,
            "seed_scheme": ("SeedSequence([20261107, state_id, side_id, "
                            "100*ieta+ipt])"),
            "estimator": ("t8a_u1_k5_recheck.bootstrap_errors_arrays unchanged "
                          "(Poisson(1) event multipliers)"),
            "per_cell_timeout_s": CELL_TIMEOUT_S,
            "fallback_reps": TIMEOUT_REPS,
            "n_100rep_fallbacks": sum(
                1 for m in cell_meta.values() if m.get("timed_out_200")),
            "wall_s": boot_run["wall_s"],
            "workers": boot_run["workers"],
            "timeouts": boot_run["timeouts"],
            "failures": boot_run["failures"],
            "plan_path": rel(PLAN_JSON),
            "cells": cells_out,
        },
        "variants": comp["variants"],
        "sensitivity": comp["sensitivity"],
        "headline": comp["headline"],
        "reproduction": comp["reproduction"],
        "common_measured_set": comp["common_measured_set"],
        "original_22_survival": comp["original_22_survival"],
        "notes": comp["notes"],
        "runtime_s": {
            "driver_wall_s": round(time.time() - t_driver, 1),
            "bootstrap_wall_s": boot_run["wall_s"],
            "compute_variants_s": comp["runtime_s"],
        },
    }
    U.write_json(args.out, final)
    log("wrote %s (%.1f s total)" % (rel(args.out), time.time() - t_driver))
    return 0


if __name__ == "__main__":
    sys.exit(main())
