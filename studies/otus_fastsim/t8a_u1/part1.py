# -*- coding: utf-8 -*-
"""T8a U1: recheck of the T4c K5-2 peak pulls under two candidate explanations.

REPORT ONLY.  Nothing here changes a rule, a prior, a fit or a bias setting.

Background (task book T8a section 2 U1): the T4c K5-2 comparison of the weighted
biased priors (work/priors/biased_v1) against the unbiased T4b priors produced
22 |pull| >= 3 entries in J/psi and psi(2S).  Two candidate explanations are
tested here, without generating a single new event:

  change 1 (population): apply the same K4 storage selection that was applied
      when biased_v1 was generated (code/t4c_onia_bias_gen.cc lines 127-129:
      both final muons pT > 2.5 GeV and |eta| < 2.5) to the unbiased reference
      side, then redo the per-cell comparison.  The cut is applied to the
      GENERATOR-LEVEL muons of the reference prior (pt1, eta1, pt2, eta2 columns
      of the npz), exactly as the generator applied it, before smearing; the
      smeared cache arrays are row-aligned with the priors, so masking rows is
      identical to masking the priors before smearing.  On the biased side the
      same mask is evaluated as a check: 0 rows are removed (the stored products
      are already cut).

  change 2 (error): the biased-side fit error is inflated to effective
      statistics N_eff = (sum w)^2 / sum w^2 instead of the weighted row count
      sum w:  err_b -> err_b * sqrt(sum_w2 / sum_w) over the fit window, which is
      sqrt(sum w / N_eff).  Cross-checked against an event-level weighted
      bootstrap of the biased side (200 resamples, Poisson(1) multipliers per
      event, seed 20261107), which reproduces the standard sqrt(sum w^2)
      variance of a weighted histogram.

Reported: |pull| >= 3 counts for change 1 only, change 2 only, and both, with
the expected count 0.27% x n_tests; plus the baseline reproduction of the T4c
K5 JSON (22 entries) as a self-check.

Read-only: the T4c cache (work/t4c_k56_work/cache), the priors and the T4c K5
JSON are only read.  The only file written is verify/T8a/U1_k5_recheck.json
(or a --out path under work/u1_tmp/ for test runs).

usage:  py -3.10 code/t8a_u1_k5_recheck.py [--reps 200] [--states jpsi,psi2s]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import t4c_k6_common as K      # noqa: E402  (T4c shared helpers, read-only import)
import t4c_k6_run as R         # noqa: E402  (T4c cell preparation, read-only import)
import t4b_g4_common as C      # noqa: E402  (fit cores / grid)

STATE_ORDER = ("jpsi", "psi2s", "ups1s")
MODELS = K.ROLES
SIDES = K.SIDES
CELLS = list(R.CELLS)
CELL_BY_LABEL = {R._cell_label(ie, ip): (ie, ip) for ie, ip in CELLS}
PULL_LIMIT = 3.0
P_TWO_SIDED_3SIGMA = 0.0026997960632602113     # 0.27 % (2 * (1 - Phi(3)))
SEED_BOOT = 20261107
N_BOOT = 200
CACHE_DIR = os.path.join(K.WORK, "cache")
K5_JSON = K.K5_JSON
OUT_JSON = os.path.join(ROOT, "verify", "T8a", "U1_k5_recheck.json")
STORE_PT = 2.5
STORE_ETA = 2.5

REF_MASK_MODES = {
    "none": "no reference-side storage cut (T4c K5-2 convention)",
    "all": ("K4 storage cut (both final muons pT>2.5, |eta|<2.5) applied to every "
            "unbiased reference (no-FSR zprior reference and fsr_v1 FSR reference)"),
    "fsr_only": ("K4 storage cut applied only to the fsr_v1 (FSR) reference; the "
                 "no-FSR zprior reference is left uncut (literal reading of 'fsr_v1 side')"),
}
ERR_MODES = {
    "fit": "biased-side error = fit covariance error (T4c K5-2 convention)",
    "neff": ("biased-side error = fit error * sqrt(sum_w2/sum_w) over the fit window "
             "(effective statistics N_eff=(sum w)^2/sum w^2 instead of sum w)"),
    "bootstrap": ("biased-side error = std of 200 event-level weighted bootstrap "
                  "refits (Poisson(1) multipliers, seed 20261107)"),
}

VARIANTS = [
    ("baseline", "none", "fit",
     "T4c K5-2 convention (must reproduce verify/T4c/K5_crosscheck.json)"),
    ("filter_all", "all", "fit", "change 1 only (all unbiased references cut)"),
    ("filter_fsr", "fsr_only", "fit", "change 1 only (fsr_v1 reference cut only)"),
    ("neff", "none", "neff", "change 2 only (N_eff error)"),
    ("both_all", "all", "neff", "change 1 + change 2 (all references cut)"),
    ("both_fsr", "fsr_only", "neff", "change 1 + change 2 (fsr_v1 reference cut only)"),
    ("bootstrap", "none", "bootstrap", "change 2 only, bootstrap error"),
    ("filter_all_bootstrap", "all", "bootstrap", "change 1 + change 2, bootstrap error"),
]


def log(msg):
    print(str(msg), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(obj):
    return C.json_clean(obj)


def write_json(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, indent=2, allow_nan=False)
    return path


# --------------------------------------------------------------------------- #
# inputs: cached smeared arrays (read-only) + generator-level prior columns
# --------------------------------------------------------------------------- #
def load_cached(state, kind, side):
    tag = "%s_%s_%s" % (kind, state, side)
    npz = os.path.join(CACHE_DIR, tag + ".npz")
    meta_p = os.path.join(CACHE_DIR, tag + ".json")
    if not (os.path.isfile(npz) and os.path.isfile(meta_p)):
        raise FileNotFoundError("T4c cache missing for %s" % tag)
    with np.load(npz) as z:
        sd = {k: np.asarray(z[k]) for k in z.files}
    meta = K.read_json(meta_p)
    return sd, meta


def prior_gen_columns(state, kind, side):
    """Generator-level muon columns of the prior files + the K4 storage mask."""
    paths = R.side_paths(state, kind, side)
    p = K.load_priors(paths, state, with_weight=(kind == "biased"),
                      need_weight=(kind == "biased"))
    mask = ((p["pt1"] > STORE_PT) & (np.abs(p["eta1"]) < STORE_ETA) &
            (p["pt2"] > STORE_PT) & (np.abs(p["eta2"]) < STORE_ETA))
    w = p.get("weight")
    info = {
        "paths": [os.path.relpath(x, ROOT).replace(os.sep, "/") for x in paths],
        "sha256": [sha256(x) for x in paths],
        "n_rows": int(p["n"]),
        "n_storage_pass": int(np.count_nonzero(mask)),
        "frac_storage_pass": float(np.mean(mask)) if p["n"] else None,
        "n_storage_removed": int(np.count_nonzero(~mask)),
        "weight_summary": K.weight_summary(w) if w is not None else None,
    }
    return mask, info


def verify_cache_meta(meta, state, kind, side):
    """The T4c cache key must correspond to the current T4c code and inputs."""
    code_now = {"common_sha256": sha256(os.path.join(HERE, "t4c_k6_common.py")),
                "run_sha256": sha256(os.path.join(HERE, "t4c_k6_run.py"))}
    key = meta.get("key") or {}
    return {
        "tag": meta.get("tag"), "n": meta.get("n"), "seed": meta.get("seed"),
        "code_key_matches_current": bool(key.get("code") == code_now),
        "code_key_cached": key.get("code"), "code_key_current": code_now,
        "inputs_sha256_cached": [x.get("sha256") for x in (meta.get("inputs") or [])],
        "input_paths_cached": [x.get("path") for x in (meta.get("inputs") or [])],
    }


# --------------------------------------------------------------------------- #
# per-cell histograms (same convention as R.cell_blocks_side, optional row mask)
# --------------------------------------------------------------------------- #
def cell_blocks(sd, spec, mask=None):
    out = {}
    for c, idx in enumerate(R.cell_index_map(sd)):
        ie, ip = CELLS[c]
        if mask is not None:
            idx = idx[mask[idx]]
        h, sw2 = K.hist_w(sd["m_reco"][idx], sd["w"][idx], spec)
        ws = K.window_stats(h, sw2, spec)
        out[(ie, ip)] = {
            "h": h, "ws": ws, "n": int(idx.size),
            "sum_w_total": float(sd["w"][idx].sum()) if idx.size else 0.0,
            "m_ref": R._mass_ref_w(sd, idx, spec),
        }
    return out


def neff_scale(ws):
    """sqrt(sum_w2 / sum_w) = sqrt(sum_w / n_eff); 1.0 for weight-1 samples."""
    sw = float(ws.get("sum_w", 0.0))
    sw2 = float(ws.get("sum_w2", 0.0))
    if not (np.isfinite(sw) and np.isfinite(sw2)) or sw <= 0.0 or sw2 <= 0.0:
        return None
    return float(math.sqrt(sw2 / sw))


def fit_block(blk, spec, model, tag):
    return K.fit_w(blk["h"], spec, model, tag, blk["ws"], m_ref=blk["m_ref"])
