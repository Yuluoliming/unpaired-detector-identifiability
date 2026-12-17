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
