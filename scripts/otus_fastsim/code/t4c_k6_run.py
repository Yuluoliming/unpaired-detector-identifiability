# -*- coding: utf-8 -*-
"""T4c K6: FSR impact per anchor cell for the biased onia priors.

Modes
  regression : T4b priors, weight=1 -> K6 pipeline pooled tiers; compare with
               verify/T4b/G4_fsr_anchor_impact.json (tolerance 1e-6 relative)
  k6         : K4 biased priors (work/priors/biased_v1) -> per-cell Delta mu/mu,
               Delta sigma/sigma, independent + batch-paired errors, J/psi
               same-cell ratios, figures verify/T4c/figs/K6_<state>.png
  all        : regression, then k6 if the K4 products are complete
  inspect    : print only which inputs exist

Only difference vs T4b G4: the mass histogram is weighted (sum w) and its
statistical error uses sum w^2; the fit itself stays unweighted least squares
(identical fit cores), and the fit gate uses n_eff = (sum w)^2 / sum w^2.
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

import t4c_k6_common as K   # noqa: E402
import t4b_g4_common as C   # noqa: E402

CACHE_VERSION = 1
CACHE_DIR = os.path.join(K.WORK, "cache")
STATE_ORDER = ("jpsi", "psi2s", "ups1s")
MODELS = K.ROLES
SIDES = K.SIDES
TIERS = ("all", "eta_acc", "anchor_acc")
ETA_EDGES = C.ETA_EDGES
PT_EDGES = C.PT_EDGES
CELLS = [(i, j) for i in range(len(ETA_EDGES) - 1) for j in range(len(PT_EDGES) - 1)]
TOL = 1e-6


def log(msg):
    print(str(msg), flush=True)


def _cell_label(ie, ip):
    return "e%dp%d" % (ie, ip)


# --------------------------------------------------------------------------- #
# inputs / cache
# --------------------------------------------------------------------------- #
def side_paths(state, kind, side):
    cfg = K.REF_STATES[state] if kind == "ref" else K.BIAS_STATES[state]
    return [os.path.abspath(p) for p in cfg[side]]


def _code_key():
    return {
        "common_sha256": K.sha256_file(os.path.join(HERE, "t4c_k6_common.py")),
        "run_sha256": K.sha256_file(os.path.abspath(__file__)),
    }


def prepare_side(state, kind, side, use_cache=True, refresh=False):
    """Load + smear one (set, state, side).  Cached under work/t4c_k56_work/cache.

    Cache key = input file sha256 + seed + code hashes, so any change in the
    inputs or in the K6 code invalidates it.
    """
    paths = side_paths(state, kind, side)
    missing = [p for p in paths if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError("missing input: %s" % "; ".join(missing))
    tag = "%s_%s_%s" % (kind, state, side)
    cache_npz = os.path.join(CACHE_DIR, tag + ".npz")
    cache_meta = os.path.join(CACHE_DIR, tag + ".json")
    key = {"version": CACHE_VERSION, "seed": int(K.SEED), "state": state,
           "kind": kind, "side": side,
           "shas": [K.sha256_file(p) for p in paths],
           "code": _code_key()}
    os.makedirs(CACHE_DIR, exist_ok=True)
    if not refresh and use_cache and os.path.isfile(cache_npz) and os.path.isfile(cache_meta):
        meta = K.read_json(cache_meta)
        if meta.get("key") == key:
            with np.load(cache_npz) as z:
                sd = {k: z[k] for k in z.files}
            sd["meta"] = meta
            log("  [%s] cache hit n=%d" % (tag, sd["m_reco"].size))
            return sd
    t0 = time.time()
    p = K.load_priors(paths, state, with_weight=(kind == "biased"),
                      need_weight=(kind == "biased"))
    w = p.get("weight")
    if w is None:
        w = np.ones(p["n"], dtype=np.float64)
    log("  [%s] loaded n=%d, smearing seed=%d ..." % (tag, p["n"], K.SEED))
    sm = C.smear_prior(p, K.SEED)
    k = C.kinematics(p, sm, with_gen=False)
    sd = {
        "m_reco": np.asarray(k["m_reco"], dtype=np.float64),
        "w": np.asarray(w, dtype=np.float64),
        "ieta": np.asarray(k["ieta"], dtype=np.int8),
        "ipt": np.asarray(k["ipt"], dtype=np.int8),
        "pt1_reco": np.asarray(k["pt1_reco"], dtype=np.float64),
        "pt2_reco": np.asarray(k["pt2_reco"], dtype=np.float64),
        "eta1_reco": np.asarray(k["eta1_reco"], dtype=np.float64),
        "eta2_reco": np.asarray(k["eta2_reco"], dtype=np.float64),
    }
    subset = None
    if kind == "biased":
        subset = "nofsr" if side == "noFSR" else "fsr"
    meta = {
        "key": key, "tag": tag, "state": state, "kind": kind, "side": side,
        "subset": subset, "seed": int(K.SEED), "n": int(p["n"]),
        "n_muons_smeared": int(2 * p["n"]),
        "inputs": [K.file_record(x, "prior") for x in paths],
        "weight_summary": K.weight_summary(w),
        "smear_flags": C.flags_summary(sm["flags"]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    np.savez(cache_npz, **sd)
    K.write_json(cache_meta, meta)
    sd["meta"] = meta
    log("  [%s] cached in %.1fs" % (tag, time.time() - t0))
    return sd


def tier_masks(sd):
    ones = np.ones(sd["m_reco"].size, dtype=bool)
    eta = (np.abs(sd["eta1_reco"]) < 2.4) & (np.abs(sd["eta2_reco"]) < 2.4)
    acc = eta & (sd["pt1_reco"] > 3.5) & (sd["pt2_reco"] > 3.5)
    return {"all": ones, "eta_acc": eta, "anchor_acc": acc}


TIER_DEFS = {
    "all": "all pairs, no acceptance cut",
    "eta_acc": "both muons |eta_reco| < 2.4",
    "anchor_acc": ("both muons |eta_reco| < 2.4 AND both muons pt_reco > 3.5 GeV "
                   "(RECONSTRUCTED)"),
}


# --------------------------------------------------------------------------- #
# cell / pooled records
# --------------------------------------------------------------------------- #
def cell_index_map(sd):
    cid = sd["ieta"].astype(np.int32) * 5 + sd["ipt"].astype(np.int32)
    return [np.flatnonzero(cid == c) for c in range(len(CELLS))]


def _hist_from_idx(sd, idx, spec):
    h, sw2 = K.hist_w(sd["m_reco"][idx], sd["w"][idx], spec)
    return h, K.window_stats(h, sw2, spec)


def _mass_ref_w(sd, idx, spec):
    lo, hi = spec["fit"]
    v = sd["m_reco"][idx]
    w = sd["w"][idx]
    sel = (v >= lo) & (v <= hi)
    return K.weighted_median_sigma68(v[sel], w[sel])


def _hist_moments(h, spec):
    """Weighted median/sigma68 from a already-binned histogram (fit window only)."""
    c = C.bin_centers(spec)
    lo, hi = spec["fit"]
    sel = (c >= lo) & (c <= hi)
    return K.weighted_median_sigma68(c[sel], h[sel])


def cell_blocks_side(sd, spec):
    """One weighted histogram + window stats + moments per cell."""
    out = {}
    for c, idx in enumerate(cell_index_map(sd)):
        ie, ip = CELLS[c]
        h, ws = _hist_from_idx(sd, idx, spec)
        out[(ie, ip)] = {
            "h": h, "ws": ws, "n": int(idx.size),
            "sum_w_total": float(sd["w"][idx].sum()),
            "m_ref": _mass_ref_w(sd, idx, spec),
        }
    return out


def pooled_record(den, num, spec, tier, mask_den, mask_num):
    hb, sw2b = K.hist_w(den["m_reco"][mask_den], den["w"][mask_den], spec)
    ha, sw2a = K.hist_w(num["m_reco"][mask_num], num["w"][mask_num], spec)
    wsb = K.window_stats(hb, sw2b, spec)
    wsa = K.window_stats(ha, sw2a, spec)
    fits = {}
    for m in MODELS:
        fits[m] = {
            "noFSR": K.fit_w(hb, spec, m, "pooled_%s_%s_%s" % (tier, m, "noFSR"), wsb),
            "FSR": K.fit_w(ha, spec, m, "pooled_%s_%s_%s" % (tier, m, "FSR"), wsa),
        }
    rec = {
        "tier": tier,
        "definition": TIER_DEFS[tier],
        "bin_width_MeV": 1000.0 * float(spec["m_edges"][1] - spec["m_edges"][0]),
        "fit_range_GeV": list(spec["fit"]),
        "n_pairs_premask_noFSR": int(den["m_reco"].size),
        "n_pairs_premask_FSR": int(num["m_reco"].size),
        "n_pairs_noFSR": int(np.count_nonzero(mask_den)),
        "n_pairs_FSR": int(np.count_nonzero(mask_num)),
        "sum_w_noFSR": float(den["w"][mask_den].sum()),
        "sum_w_FSR": float(num["w"][mask_num].sum()),
        "n_eff_noFSR": float(wsb["n_eff"]),
        "n_eff_FSR": float(wsa["n_eff"]),
        "m_ref_noFSR": _mass_ref_w(den, np.flatnonzero(mask_den), spec),
        "m_ref_FSR": _mass_ref_w(num, np.flatnonzero(mask_num), spec),
        "fits": fits,
        "status": K.cell_status(wsb["n_eff"], wsa["n_eff"], fits),
    }
    rec["dmu_over_mu"] = {m: _delta_dict(fits[m]["FSR"], fits[m]["noFSR"], "mu") for m in MODELS}
    rec["dsigma_over_sigma"] = {m: _delta_dict(fits[m]["FSR"], fits[m]["noFSR"], "sigma")
                                for m in MODELS}
    return rec


def _delta_dict(fit_alt, fit_base, key):
    d = K.delta(fit_alt, fit_base, key)
    if d is None:
        return {"value": None, "err": None, "err_indep": None,
                "note": "not converged or missing parameter"}
    return {"value": d["value"], "err": d["err"], "err_indep": d["err"],
            "note": "err = independent-sample error sqrt(err_FSR^2+err_noFSR^2)/|x_noFSR|"}


# --------------------------------------------------------------------------- #
# batch pairing (paired-sample error)
# --------------------------------------------------------------------------- #
def batch_setup(sd):
    """Row blocks per K4 batch + per-event batch index (None for T4b refs)."""
    meta = sd["meta"]
    if meta.get("kind") != "biased":
        return None
    blocks, info = K.load_batch_blocks(meta["state"], meta["subset"], meta["n"])
    if blocks is None:
        return {"blocks": None, "info": info, "bidx": None}
    bidx = np.full(meta["n"], -1, dtype=np.int32)
    for i, b in enumerate(blocks):
        bidx[b["start"]:b["end"]] = i
    return {"blocks": blocks, "info": info, "bidx": bidx}


def pair_map(bs_den, bs_alt):
    """Pair noFSR/FSR batches by seed (same seed on both sides in K4)."""
    if not bs_den or not bs_alt or not bs_den.get("blocks") or not bs_alt.get("blocks"):
        return []
    by_seed_den = {b["seed"]: (i, b) for i, b in enumerate(bs_den["blocks"])}
    by_seed_alt = {b["seed"]: (i, b) for i, b in enumerate(bs_alt["blocks"])}
    out = []
    for seed in sorted(set(by_seed_den) & set(by_seed_alt)):
        out.append((seed, by_seed_den[seed][0], by_seed_alt[seed][0]))
    return out


def per_batch_deltas(den, num, bs_den, bs_alt, idx_den, idx_num, pairs, spec, min_sumw=500.0):
    """Fit-based and moment-based per-batch deltas for one cell."""
    out = {"models": {m: {"mu": [], "sigma": []} for m in MODELS},
           "moments": {"mu": [], "sigma": []},
           "n_fit_batches": 0, "n_moment_batches": 0, "seeds": [p[0] for p in pairs]}
    if not pairs:
        return out
    lo, hi = spec["fit"]
    for _seed, ib, ia in pairs:
        b = bs_den["blocks"][ib]
        a = bs_alt["blocks"][ia]
        sd_b = idx_den[(idx_den >= b["start"]) & (idx_den < b["end"])]
        sd_a = idx_num[(idx_num >= a["start"]) & (idx_num < a["end"])]
        if sd_b.size == 0 or sd_a.size == 0:
            continue
        hb, wsb = _hist_from_idx(den, sd_b, spec)
        ha, wsa = _hist_from_idx(num, sd_a, spec)
        if wsb["sum_w"] >= min_sumw and wsa["sum_w"] >= min_sumw:
            out["n_fit_batches"] += 1
            for m in MODELS:
                fb = K.fit_w(hb, spec, m, "batch_%s_%s" % (m, "noFSR"), wsb)
                fa = K.fit_w(ha, spec, m, "batch_%s_%s" % (m, "FSR"), wsa)
                for key in ("mu", "sigma"):
                    d = K.delta(fa, fb, key)
                    out["models"][m][key].append(None if d is None else d["value"])
        # moment version (always available, cheap)
        vb, wb = den["m_reco"][sd_b], den["w"][sd_b]
        va, wa = num["m_reco"][sd_a], num["w"][sd_a]
        sb = (vb >= lo) & (vb <= hi)
        sa = (va >= lo) & (va <= hi)
        mb = K.weighted_median_sigma68(vb[sb], wb[sb])
        ma = K.weighted_median_sigma68(va[sa], wa[sa])
        if mb and ma and mb["median"] and mb["sigma68"] and mb["sigma68"] > 0:
            out["n_moment_batches"] += 1
            out["moments"]["mu"].append((ma["median"] - mb["median"]) / mb["median"])
            out["moments"]["sigma"].append((ma["sigma68"] - mb["sigma68"]) / mb["sigma68"])
    return out


def _paired_block(deltas_b, min_batches=3):
    return K.paired_error(deltas_b, min_batches=min_batches)


# --------------------------------------------------------------------------- #
# batch-level paired bootstrap (fit-level paired error when per-batch fits are
# impossible at the K4 occupancy: a single batch holds O(1-10) events per cell)
# --------------------------------------------------------------------------- #
def _batch_hist_matrix(sd, idx, blocks, pair_idx, spec):
    """Per-batch weighted histograms for one cell: (H, S) with rows=batch pairs."""
    edges = spec["m_edges"]
    nb = len(edges) - 1
    pos = np.asarray(idx, dtype=np.int64)
    im_all = np.searchsorted(edges, sd["m_reco"][pos], side="right") - 1
    ok_all = (im_all >= 0) & (im_all < nb)
    w_all = sd["w"][pos]
    H = np.zeros((len(pair_idx), nb), dtype=np.float64)
    S = np.zeros((len(pair_idx), nb), dtype=np.float64)
    for k, ib in enumerate(pair_idx):
        b = blocks[ib]
        lo = int(np.searchsorted(pos, b["start"], side="left"))
        hi = int(np.searchsorted(pos, b["end"], side="left"))
        if hi <= lo:
            continue
        ok = ok_all[lo:hi]
        im = im_all[lo:hi][ok]
        w = w_all[lo:hi][ok]
        H[k] = np.bincount(im, weights=w, minlength=nb)
        S[k] = np.bincount(im, weights=w * w, minlength=nb)
    return H, S


def paired_bootstrap(den, num, idx_den, idx_alt, blocks_den, blocks_alt, pairs, spec,
                     n_boot=100, seed=20261109):
    """Batch-resampled paired bootstrap of the fit-level Delta mu/mu, Delta sigma/sigma.

    The same seed-paired batch indices are resampled with replacement on both
    sides, the per-batch histograms are summed, both sides are refitted, and the
    error is the std(ddof=1) of the replicate Deltas.  This captures the
    same-seed correlation that the independent-sample error ignores, without
    requiring a fit per single batch (which the K4 occupancy cannot support).
    """
    out = {"n_boot": int(n_boot), "seed": int(seed), "n_pairs": len(pairs),
           "method": ("resample the same-seed batch pairs with replacement, sum the "
                      "per-batch weighted histograms on both sides, refit, "
                      "err = std(ddof=1) of replicate Delta"),
           "models": {m: {"mu": {}, "sigma": {}} for m in MODELS}}
    if not pairs or n_boot <= 0:
        return out
    pd = [p[1] for p in pairs]
    pa = [p[2] for p in pairs]
    Hd, Sd = _batch_hist_matrix(den, idx_den, blocks_den, pd, spec)
    Ha, Sa = _batch_hist_matrix(num, idx_alt, blocks_alt, pa, spec)
    rng = np.random.default_rng(seed)
    n = len(pairs)
    raw = {m: {"mu": [], "sigma": []} for m in MODELS}
    for _b in range(int(n_boot)):
        pick = rng.integers(0, n, n)
        hd = Hd[pick].sum(axis=0)
        sd2 = Sd[pick].sum(axis=0)
        ha = Ha[pick].sum(axis=0)
        sa2 = Sa[pick].sum(axis=0)
        wd = K.window_stats(hd, sd2, spec)
        wa = K.window_stats(ha, sa2, spec)
        md = _hist_moments(hd, spec)
        ma = _hist_moments(ha, spec)
        for m in MODELS:
            fd = K.fit_w(hd, spec, m, "boot_noFSR", wd, m_ref=md)
            fa = K.fit_w(ha, spec, m, "boot_FSR", wa, m_ref=ma)
            for key in ("mu", "sigma"):
                d = K.delta(fa, fd, key)
                raw[m][key].append(None if d is None else float(d["value"]))
    for m in MODELS:
        for key in ("mu", "sigma"):
            vals = [x for x in raw[m][key] if x is not None]
            blk = {"err": (float(np.std(vals, ddof=1)) if len(vals) >= 2 else None),
                   "mean": (float(np.mean(vals)) if vals else None),
                   "n_ok": len(vals), "n_boot": int(n_boot)}
            if blk["err"] is None:
                blk["reason"] = "fewer than 2 converged bootstrap replicates"
            out["models"][m][key] = blk
    return out


# --------------------------------------------------------------------------- #
# cell record (K6)
# --------------------------------------------------------------------------- #
def build_cell(state, ie, ip, block_den, block_alt, deltas_fit, deltas_mom, spec,
               min_sumw_fit=500.0):
    fits = {}
    for m in MODELS:
        fits[m] = {
            "noFSR": K.fit_w(block_den["h"], spec, m,
                             "%s_%s_%s_%s" % (state, _cell_label(ie, ip), m, "noFSR"),
                             block_den["ws"], m_ref=block_den["m_ref"]),
            "FSR": K.fit_w(block_alt["h"], spec, m,
                           "%s_%s_%s_%s" % (state, _cell_label(ie, ip), m, "FSR"),
                           block_alt["ws"], m_ref=block_alt["m_ref"]),
        }
    status = K.cell_status(block_den["ws"]["n_eff"], block_alt["ws"]["n_eff"], fits)
    cell = {
        "label": _cell_label(ie, ip),
        "ieta": int(ie),
        "ipt": int(ip),
        "abseta": list(C.cell_bounds(ie, ip)[:2]),
        "apt": list(C.cell_bounds(ie, ip)[2:]),
        "n_noFSR": block_den["n"],
        "n_FSR": block_alt["n"],
        "sum_w_noFSR": block_den["sum_w_total"],
        "sum_w_FSR": block_alt["sum_w_total"],
        "n_window_noFSR": int(round(block_den["ws"]["sum_w"])),
        "n_window_FSR": int(round(block_alt["ws"]["sum_w"])),
        "n_eff_noFSR": block_den["ws"]["n_eff"],
        "n_eff_FSR": block_alt["ws"]["n_eff"],
        "m_ref_noFSR": block_den["m_ref"],
        "m_ref_FSR": block_alt["m_ref"],
        "fits": fits,
        "status": status,
        "dmu_over_mu": {},
        "dsigma_over_sigma": {},
        "moments": {
            "noFSR": block_den["m_ref"], "FSR": block_alt["m_ref"],
            "dmu_over_mu": None, "dsigma_over_sigma": None,
        },
    }
    for m in MODELS:
        for key, name in (("mu", "dmu_over_mu"), ("sigma", "dsigma_over_sigma")):
            d = _delta_dict(fits[m]["FSR"], fits[m]["noFSR"], key)
            paird = deltas_fit["models"][m][key] if deltas_fit else []
            pb = _paired_block(paird)
            if deltas_fit is None:
                pb = {"err": None, "n_batches": 0,
                      "reason": ("fit-based paired error not computed for this cell "
                                 "(n_eff<200 on both sides, or no seed-paired batches)")}
            else:
                pb["n_fit_batches"] = deltas_fit["n_fit_batches"]
                pb["n_moment_batches"] = deltas_fit["n_moment_batches"]
                if pb.get("err") is None:
                    pb["reason"] = ("only %d seed-paired batch fits passed the "
                                    "sum_w>=%.0f per-batch gate (need >=3); see "
                                    "cell['moments'] for the moment-based paired error"
                                    % (deltas_fit["n_fit_batches"], min_sumw_fit))
            if pb.get("err") is None:
                pb.pop("values", None)
            d["err_paired"] = pb.get("err")
            d["paired"] = pb
            cell[name][m] = d
    md = deltas_mom or {"moments": {"mu": [], "sigma": []}}
    for key, name in (("mu", "dmu_over_mu"), ("sigma", "dsigma_over_sigma")):
        vals = md["moments"][key] if md else []
        pb = _paired_block(vals)
        if pb.get("err") is None:
            pb.pop("values", None)
        cell["moments"][name] = {
            "value": (float(np.mean(vals)) if vals else None),
            "err_paired": pb.get("err"),
            "paired": pb,
            "note": "robust moments: weighted median / sigma68 (16-84%), mean of per-batch deltas",
        }
    for m in MODELS:
        cell["dmu_over_mu"][m]["err_paired_moments"] = \
            cell["moments"]["dmu_over_mu"].get("err_paired")
        cell["dsigma_over_sigma"][m]["err_paired_moments"] = \
            cell["moments"]["dsigma_over_sigma"].get("err_paired")
    # a cell with 200<=n_eff in one side only is fitted on both sides; record why a
    # delta may be null (any model x mu/sigma, not just model A)
    any_null = any(cell[name][m]["value"] is None
                   for name in ("dmu_over_mu", "dsigma_over_sigma") for m in MODELS)
    if any_null:
        cell["reasons"] = _null_reasons(fits, status)
    return cell


def _null_reasons(fits, status):
    r = []
    if status == "insufficient":
        r.append("n_eff<200 in at least one side: fit not attempted")
    for m in MODELS:
        for s in SIDES:
            f = fits[m][s]
            if not f.get("converged"):
                r.append("%s/%s: %s" % (m, s, f.get("error", "not converged")))
    return r


# --------------------------------------------------------------------------- #
# J/psi same-cell ratio
# --------------------------------------------------------------------------- #
def load_anchor_table():
    """Same-cell anchor errors from verify/T4b/lead_anchor_errors.json (+usable flags)."""
    lead = K.read_json(K.LEAD_ANCHOR_ERRORS)
    g4 = K.read_json(K.G4_JSON)
    usable = {}
    for row in ((g4.get("resonances", {}).get("jpsi", {}) or {}).get("anchor", {}) or {}).get("cells", []):
        usable[(int(row["ieta"]), int(row["ipt"]))] = row
    table = {}
    for row in ((lead.get("regions", {}) or {}).get("jpsi", {}) or {}).get("rows", []):
        ab = row["abseta"]
        ap = row["apt"]
        ie = int(np.clip(np.searchsorted(ETA_EDGES, ab[0], side="right") - 1, 0, 3))
        ip = int(np.clip(np.searchsorted(PT_EDGES, ap[0], side="right") - 1, 0, 4))
        u = usable.get((ie, ip), {})
        table[(ie, ip)] = {
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/lead_anchor_errors.json regions.jpsi.rows[] matched by abseta/apt",
            "abseta": [float(ab[0]), float(ab[1])],
            "apt": [float(ap[0]), float(ap[1])],
            "mu_GeV": float(row["mu"]),
            "mu_err_GeV": float(row["mu_err"]),
            "sigma_GeV": float(row["sigma"]),
            "sigma_err_GeV": float(row["sigma_err"]),
            "rel_mu_err": float(row["rel_mu_err"]),
            "rel_sigma_err": float(row["rel_sigma_err"]),
            "n_window": int(row["n_window"]),
            "usable_csv": u.get("usable"),
            "csv_reason": u.get("reason") or "",
        }
    return table


def anchor_usability(anchor):
    """Return (ok, reason) for using this anchor cell as a denominator."""
    if anchor is None:
        return False, "no anchor row for this cell"
    if str(anchor.get("usable_csv", "1")).strip() in ("0", "False", "false"):
        return False, "anchors_jpsi_v1.csv usable=0 (%s)" % (anchor.get("csv_reason") or "no reason")
    if not np.isfinite(anchor["rel_mu_err"]) or not np.isfinite(anchor["rel_sigma_err"]):
        return False, "non-finite anchor error"
    if anchor["rel_sigma_err"] > 0.25:
        return False, "anchor sigma unresolved (rel_sigma_err=%.3f>0.25)" % anchor["rel_sigma_err"]
    if anchor["sigma_GeV"] <= 0.0006:
        return False, "anchor sigma at fit lower bound (%.6f GeV)" % anchor["sigma_GeV"]
    if not (3.03 < anchor["mu_GeV"] < 3.16):
        return False, "anchor mu off the J/psi peak (%.6f GeV)" % anchor["mu_GeV"]
    return True, None


def attach_anchor_ratio(cell, anchor):
    ok, reason = anchor_usability(anchor)
    blk = {
        "anchor": anchor,
        "usable": bool(ok),
        "reason": reason,
        "ratio_mu": {}, "ratio_sigma": {},
        "definition": "|Delta x/x| / (x_err/x)_anchor from lead_anchor_errors.json",
    }
    for m in MODELS:
        d = cell["dmu_over_mu"][m]
        s = cell["dsigma_over_sigma"][m]
        if not ok:
            blk["ratio_mu"][m] = None
            blk["ratio_sigma"][m] = None
            continue
        blk["ratio_mu"][m] = (abs(d["value"]) / anchor["rel_mu_err"]
                              if d.get("value") is not None and anchor["rel_mu_err"] > 0 else None)
        blk["ratio_sigma"][m] = (abs(s["value"]) / anchor["rel_sigma_err"]
                                 if s.get("value") is not None and anchor["rel_sigma_err"] > 0 else None)
    cell["anchor_ratio"] = blk
    return cell


# --------------------------------------------------------------------------- #
# regression
# --------------------------------------------------------------------------- #
TASKBOOK_TARGETS = {
    # taskbook text (labels as written there -- the sides are swapped vs G4 JSON)
    "jpsi_all": {"tier": "all", "label_as_written": "noFSR",
                 "mu": 3.092881, "sigma": 0.038118, "n": 300000},
    "jpsi_all_other": {"tier": "all", "label_as_written": "FSR",
                       "mu": 3.094573, "sigma": 0.037579, "n": 319226},
    "jpsi_eta_acc": {"tier": "eta_acc", "label_as_written": "noFSR",
                     "mu": 3.096295, "sigma": 0.027763, "n": 98449},
    "jpsi_eta_acc_other": {"tier": "eta_acc", "label_as_written": "FSR",
                           "mu": 3.094902, "sigma": 0.028226, "n": 105641},
}


def run_regression(use_cache=True, refresh=False, states=STATE_ORDER):
    g4 = K.read_json(K.G4_JSON)
    out = {
        "task": "T4c K6 regression check: T4b priors with weight=1 through the K6 pipeline",
        "generated_at_utc": K.utcnow_iso(),
        "script": "code/t4c_k6_run.py --mode regression",
        "pipeline_order": K.PIPELINE_ORDER,
        "tolerance_rel": TOL,
        "reference": K.file_record(K.G4_JSON, "g4_reference"),
        "note": ("The T4c taskbook quotes J/psi all as 'noFSR mu=3.092881 sigma=0.038118' "
                 "and 'FSR 3.094573/0.037579', but verify/T4b/G4_fsr_anchor_impact.json "
                 "(and docs/T4b_FSR_REPORT.md section 3.2) have 3.094573/0.037579 on the "
                 "noFSR side and 3.092881/0.038118 on the FSR side.  The comparison below "
                 "uses the G4 JSON side labels as the reference; the taskbook numbers are "
                 "matched with the side labels swapped explicitly."),
        "taskbook_label_check": {},
        "states": {},
        "verdict": {},
    }
    max_rel = 0.0
    n_fail = 0
    for st in states:
        spec = K.REF_STATES[st]["region"]
        den = prepare_side(st, "ref", "noFSR", use_cache=use_cache, refresh=refresh)
        num = prepare_side(st, "ref", "FSR", use_cache=use_cache, refresh=refresh)
        md = tier_masks(den)
        ma = tier_masks(num)
        st_out = {"label": K.REF_STATES[st]["label"], "seed": int(K.SEED),
                  "inputs": {"noFSR": den["meta"]["inputs"], "FSR": num["meta"]["inputs"]},
                  "n_events": {"noFSR": den["meta"]["n"], "FSR": num["meta"]["n"]},
                  "tiers": {}}
        g4_st = g4["resonances"][st]["pooled"]
        for tier in TIERS:
            rec = pooled_record(den, num, spec, tier, md[tier], ma[tier])
            g4_t = g4_st.get(tier)
            cmp_rows = []
            if g4_t is None:
                st_out["tiers"][tier] = {"mine": rec, "g4": None, "comparison": None}
                continue
            rec["g4_reference"] = {
                "n_pairs_noFSR": g4_t.get("n_pairs_noFSR"),
                "n_pairs_FSR": g4_t.get("n_pairs_FSR"),
                "status": g4_t.get("status"),
                "fits": g4_t.get("fits"),
                "dmu_over_mu": g4_t.get("dmu_over_mu"),
                "dsigma_over_sigma": g4_t.get("dsigma_over_sigma"),
            }
            for m in MODELS:
                for s in SIDES:
                    mine = rec["fits"][m][s]
                    ref = (g4_t["fits"][m][s])
                    row = {"model": m, "side": s,
                           "n_window_mine": mine.get("n_window"),
                           "n_window_g4": ref.get("n_window"),
                           "converged_mine": mine.get("converged"),
                           "converged_g4": ref.get("converged")}
                    for key in ("mu", "sigma", "mu_err", "sigma_err"):
                        a = mine.get(key)
                        b = ref.get(key)
                        row[key] = {"mine": a, "g4": b}
                        if a is not None and b is not None and key in ("mu", "sigma"):
                            rel = abs(a - b) / abs(b)
                            row[key]["rel_diff"] = rel
                            row[key]["pass"] = bool(rel <= TOL)
                            max_rel = max(max_rel, rel)
                            if rel > TOL:
                                n_fail += 1
                    cmp_rows.append(row)
            st_out["tiers"][tier] = {"mine": rec, "comparison": cmp_rows}
        out["states"][st] = st_out
    # taskbook label check on jpsi
    j = out["states"].get("jpsi", {}).get("tiers", {})
    for tag, t in TASKBOOK_TARGETS.items():
        tier = t["tier"]
        rec = j.get(tier, {}).get("mine")
        if not rec:
            continue
        mu_a = rec["fits"]["modelA"]["noFSR"]["mu"]
        mu_f = rec["fits"]["modelA"]["FSR"]["mu"]
        sg_a = rec["fits"]["modelA"]["noFSR"]["sigma"]
        sg_f = rec["fits"]["modelA"]["FSR"]["sigma"]
        n_a = rec["fits"]["modelA"]["noFSR"].get("n_window")
        n_f = rec["fits"]["modelA"]["FSR"].get("n_window")
        match_noFSR = (abs(mu_a - t["mu"]) < 1e-5 and abs(sg_a - t["sigma"]) < 1e-5)
        match_FSR = (abs(mu_f - t["mu"]) < 1e-5 and abs(sg_f - t["sigma"]) < 1e-5)
        out["taskbook_label_check"][tag] = {
            "taskbook": t, "my_noFSR": {"mu": mu_a, "sigma": sg_a, "n": n_a},
            "my_FSR": {"mu": mu_f, "sigma": sg_f, "n": n_f},
            "matches_noFSR_side": bool(match_noFSR),
            "matches_FSR_side": bool(match_FSR),
        }
    out["verdict"] = {
        "max_rel_diff_mu_sigma": max_rel,
        "n_failed_comparisons": n_fail,
        "pass": bool(n_fail == 0),
    }
    K.write_json(os.path.join(K.WORK, "regression_v1.json"), out)
    log("REGRESSION: max rel diff (mu,sigma) = %.3e ; failures = %d ; pass = %s"
        % (max_rel, n_fail, n_fail == 0))
    return out


# --------------------------------------------------------------------------- #
# K6 main analysis
# --------------------------------------------------------------------------- #
def k4_inputs_ready(state):
    checks = {}
    for side, subset in (("noFSR", "nofsr"), ("FSR", "fsr")):
        stem = K.bias_stem(state, subset)
        npz = os.path.join(K.BIAS_DIR, stem + ".npz")
        man = os.path.join(K.BIAS_DIR, stem + "_manifest.json")
        ok = os.path.isfile(npz) and os.path.isfile(man)
        rec = {"npz": npz, "manifest": man, "exists": bool(ok)}
        if ok:
            m = K.read_json(man)
            rec["n_rows_manifest"] = (m.get("qc") or {}).get("n_rows")
            rec["n_batches"] = (m.get("production") or {}).get("n_batches")
            rec["seeds"] = (m.get("production") or {}).get("seeds")
            rec["npz_sha256"] = (m.get("npz") or {}).get("sha256")
        checks[side] = rec
    return checks


def run_k6_state(state, use_cache=True, refresh=False, paired=True, min_sumw=500.0,
                 bootstrap=0, bootstrap_seed=20261109):
    spec = K.REF_STATES[state]["region"]
    t0 = time.time()
    checks = k4_inputs_ready(state)
    if not all(c["exists"] for c in checks.values()):
        return {"status": "blocked", "reason": "K4 products missing", "inputs": checks}
    den = prepare_side(state, "biased", "noFSR", use_cache=use_cache, refresh=refresh)
    num = prepare_side(state, "biased", "FSR", use_cache=use_cache, refresh=refresh)
    # manifest row-count cross-check
    for side, sd in (("noFSR", den), ("FSR", num)):
        mans = checks[side].get("n_rows_manifest")
        if mans is not None and int(mans) != int(sd["meta"]["n"]):
            return {"status": "blocked",
                    "reason": "npz rows != manifest qc.n_rows for %s (%d vs %s)"
                              % (side, sd["meta"]["n"], mans),
                    "inputs": checks}
    blocks_den, info_den = K.load_batch_blocks(state, "nofsr", den["meta"]["n"])
    blocks_alt, info_alt = K.load_batch_blocks(state, "fsr", num["meta"]["n"])
    bs_den = {"blocks": blocks_den, "info": info_den}
    bs_alt = {"blocks": blocks_alt, "info": info_alt}
    pairs = pair_map(bs_den, bs_alt) if paired else []
    idx_den = cell_index_map(den)
    idx_alt = cell_index_map(num)
    blk_den = cell_blocks_side(den, spec)
    blk_alt = cell_blocks_side(num, spec)
    anchor_table = load_anchor_table() if state == "jpsi" else {}
    log("  [%s] cells: fitting %d cells (%d batch pairs) ..."
        % (state, len(CELLS), len(pairs)))
    boot_settings = {"n_boot": int(bootstrap), "seed": int(bootstrap_seed),
                     "method": ("resample the same-seed batch pairs with replacement, sum the "
                                "per-batch weighted histograms on both sides, refit both sides, "
                                "err = std(ddof=1) of replicate Delta")}
    cells = []
    for ie, ip in CELLS:
        bd = blk_den[(ie, ip)]
        ba = blk_alt[(ie, ip)]
        idn = idx_den[ie * 5 + ip]
        iat = idx_alt[ie * 5 + ip]
        d_fit = None
        d_mom = None
        if pairs:
            d_mom = per_batch_deltas(den, num, bs_den, bs_alt, idn, iat, pairs, spec,
                                     min_sumw=float("inf"))  # moments only: skip batch fits
            if bd["ws"]["n_eff"] >= K.N_EFF_MIN or ba["ws"]["n_eff"] >= K.N_EFF_MIN:
                d_fit = per_batch_deltas(den, num, bs_den, bs_alt, idn, iat, pairs, spec,
                                         min_sumw=min_sumw)
        cell = build_cell(state, ie, ip, bd, ba, d_fit, d_mom, spec, min_sumw_fit=min_sumw)
        if bootstrap and pairs and min(bd["ws"]["n_eff"], ba["ws"]["n_eff"]) >= K.N_EFF_MIN:
            main_ok = any(cell["dmu_over_mu"][m].get("value") is not None for m in MODELS)
            cell["bootstrap"] = dict(boot_settings)
            if main_ok:
                boot = paired_bootstrap(den, num, idn, iat, bs_den["blocks"],
                                        bs_alt["blocks"], pairs, spec,
                                        n_boot=bootstrap, seed=bootstrap_seed)
                cell["bootstrap"]["n_pairs"] = boot["n_pairs"]
                for m in MODELS:
                    for key, name in (("mu", "dmu_over_mu"), ("sigma", "dsigma_over_sigma")):
                        src = boot["models"][m][key]
                        cell[name][m]["err_paired_boot"] = src.get("err")
                        cell[name][m]["paired_boot"] = {
                            "err": src.get("err"), "mean": src.get("mean"),
                            "n_ok": src.get("n_ok"), "n_boot": src.get("n_boot"),
                            "seed": int(bootstrap_seed),
                            "method": "batch-resampled paired bootstrap (fit level)",
                        }
                        if src.get("reason"):
                            cell[name][m]["paired_boot"]["reason"] = src["reason"]
            else:
                cell["bootstrap"]["skipped"] = ("main fit did not converge on at least one side; "
                                                "bootstrap not attempted")
                cell["bootstrap"]["n_pairs"] = len(pairs)
        if state == "jpsi":
            cell = attach_anchor_ratio(cell, anchor_table.get((ie, ip)))
        cells.append(cell)
    md = tier_masks(den)
    ma = tier_masks(num)
    pooled = [pooled_record(den, num, spec, t, md[t], ma[t]) for t in TIERS]
    summary = summarize_state(state, cells, pooled)
    rec = {
        "label": K.REF_STATES[state]["label"],
        "status": "ok",
        "generated_at_utc": K.utcnow_iso(),
        "seed": int(K.SEED),
        "native_bin_width_MeV": 1000.0 * float(spec["m_edges"][1] - spec["m_edges"][0]),
        "fit_range_GeV": list(spec["fit"]),
        "acceptance": K.ACCEPT_DEF,
        "n_events_noFSR": den["meta"]["n"],
        "n_events_FSR": num["meta"]["n"],
        "n_muons_smeared": 2 * (den["meta"]["n"] + num["meta"]["n"]),
        "weight_summary": {"noFSR": den["meta"]["weight_summary"],
                           "FSR": num["meta"]["weight_summary"]},
        "inputs": {"noFSR": den["meta"]["inputs"], "FSR": num["meta"]["inputs"]},
        "batches": {"noFSR": info_den, "FSR": info_alt,
                    "n_pairs_by_seed": len(pairs),
                    "paired_seeds": [p[0] for p in pairs]},
        "cells": cells,
        "pooled": pooled,
        "summary": summary,
        "bootstrap": (boot_settings if bootstrap else None),
        "timing_s": round(time.time() - t0, 1),
    }
    return rec


def _range_block(cells, name, model):
    vals = [c[name][model]["value"] for c in cells
            if c[name][model].get("value") is not None]
    oks = [c[name][model]["value"] for c in cells
           if c.get("status") == "ok" and c[name][model].get("value") is not None]
    if not vals:
        return {"n_cells": 0, "min": None, "max": None, "n_cells_ok_status": 0,
                "min_ok_status": None, "max_ok_status": None}
    return {"n_cells": len(vals), "min": float(min(vals)), "max": float(max(vals)),
            "n_cells_ok_status": len(oks),
            "min_ok_status": float(min(oks)) if oks else None,
            "max_ok_status": float(max(oks)) if oks else None}


def summarize_state(state, cells, pooled):
    status_counts = {}
    for c in cells:
        status_counts[c["status"]] = status_counts.get(c["status"], 0) + 1
    out = {"n_cells": len(cells), "cell_status_counts": status_counts,
           "dmu_over_mu_range": {}, "dsigma_over_sigma_range": {},
           "paired_err_available": {}, "ratio_mu_max": {}, "ratio_sigma_max": {},
           "pooled_dmu_over_mu": {}, "pooled_dsigma_over_sigma": {}}
    for m in MODELS:
        out["dmu_over_mu_range"][m] = _range_block(cells, "dmu_over_mu", m)
        out["dsigma_over_sigma_range"][m] = _range_block(cells, "dsigma_over_sigma", m)
        n_pair_mu = sum(1 for c in cells if c["dmu_over_mu"][m].get("err_paired") is not None)
        n_pair_sg = sum(1 for c in cells if c["dsigma_over_sigma"][m].get("err_paired") is not None)
        out["paired_err_available"][m] = {"dmu": n_pair_mu, "dsigma": n_pair_sg}
        n_boot_mu = sum(1 for c in cells
                        if c["dmu_over_mu"][m].get("err_paired_boot") is not None)
        n_boot_sg = sum(1 for c in cells
                        if c["dsigma_over_sigma"][m].get("err_paired_boot") is not None)
        out.setdefault("paired_boot_available", {})[m] = {"dmu": n_boot_mu,
                                                          "dsigma": n_boot_sg}
        n_mom_mu = sum(1 for c in cells
                       if c["moments"]["dmu_over_mu"].get("err_paired") is not None)
        n_mom_sg = sum(1 for c in cells
                       if c["moments"]["dsigma_over_sigma"].get("err_paired") is not None)
        out.setdefault("paired_err_available_moments", {})[m] = {"dmu": n_mom_mu,
                                                                 "dsigma": n_mom_sg}
        out["pooled_dmu_over_mu"][m] = pooled[0]["dmu_over_mu"][m]
        out["pooled_dsigma_over_sigma"][m] = pooled[0]["dsigma_over_sigma"][m]
    if state == "jpsi":
        for m in MODELS:
            rm = [(c["label"], c["anchor_ratio"]["ratio_mu"][m]) for c in cells
                  if c.get("anchor_ratio", {}).get("ratio_mu", {}).get(m) is not None]
            rs = [(c["label"], c["anchor_ratio"]["ratio_sigma"][m]) for c in cells
                  if c.get("anchor_ratio", {}).get("ratio_sigma", {}).get(m) is not None]
            rm.sort(key=lambda x: -abs(x[1]))
            rs.sort(key=lambda x: -abs(x[1]))
            out["ratio_mu_max"][m] = ({"cell": rm[0][0], "ratio": rm[0][1],
                                       "n_cells": len(rm)} if rm else None)
            out["ratio_sigma_max"][m] = ({"cell": rs[0][0], "ratio": rs[0][1],
                                          "n_cells": len(rs)} if rs else None)
    return out


# --------------------------------------------------------------------------- #
# figure
# --------------------------------------------------------------------------- #
def make_figure(state, rec, out_dir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = {(c["ieta"], c["ipt"]): c for c in rec["cells"]}
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8})
    fig = plt.figure(figsize=(17.0, 15.0))
    gs = fig.add_gridspec(8, 4, hspace=0.55, wspace=0.28)
    colors = {"modelA": "#1f6fb4", "modelB": "#e07b00"}
    blocks = (("dmu_over_mu", "Delta mu/mu"), ("dsigma_over_sigma", "Delta sigma/sigma"))
    for bi, (name, title) in enumerate(blocks):
        for ie in range(4):
            for jp, ip in enumerate(range(1, 5)):
                ax = fig.add_subplot(gs[bi * 4 + ie, jp])
                c = cells[(ie, ip)]
                vals, errs, labels, cols = [], [], [], []
                for m in MODELS:
                    d = c[name][m]
                    vals.append(d.get("value"))
                    errs.append(d.get("err"))
                    labels.append(K.MODEL_LETTER[m])
                    cols.append(colors[m])
                xs = np.arange(len(vals))
                vv = [0.0 if v is None else 100.0 * v for v in vals]
                ee = [0.0 if e is None else 100.0 * e for e in errs]
                ax.bar(xs, vv, width=0.7, color=cols, alpha=0.85, yerr=ee,
                       capsize=2, error_kw={"lw": 0.8})
                ax.axhline(0.0, color="0.4", lw=0.6)
                ax.set_xticks(xs)
                ax.set_xticklabels(labels)
                if c["status"] != "ok":
                    ax.text(0.5, 0.92, c["status"], transform=ax.transAxes,
                            ha="center", va="top", fontsize=6.5, color="crimson")
                if bi == 0:
                    ax.set_title("%s | %s eta | %.1f-%.1f GeV"
                                 % (c["label"], c["abseta"], c["apt"][0], c["apt"][1]),
                                 fontsize=7)
                ax.set_ylabel("%", fontsize=7)
                ax.tick_params(labelsize=6.5)
    fig.suptitle("%s (%s): K6 weighted-prior FSR impact per cell, seed %d\n"
                 "top: Delta mu/mu, bottom: Delta sigma/sigma (model A/B, independent-sample errors)"
                 % (rec["label"], state, rec["seed"]), fontsize=11)
    out_dir = K.FIG_DIR if out_dir is None else out_dir
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "K6_%s.png" % state)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log("  figure -> %s" % out)
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="all",
                    choices=("regression", "k6", "all", "inspect"))
    ap.add_argument("--states", default=",".join(STATE_ORDER))
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true")
    ap.add_argument("--no-paired", action="store_true")
    ap.add_argument("--min-sumw-paired", type=float, default=500.0)
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="batch-resampled paired bootstrap replicates per cell (0 = off)")
    ap.add_argument("--bootstrap-seed", type=int, default=20261109)
    ap.add_argument("--tiers-regression", default=",".join(TIERS))
    ap.add_argument("--variant", default="final", choices=("final", "interim", "smoke"),
                    help="final (default), interim or smoke K4 merge products")
    args = ap.parse_args(argv)
    states = [s for s in args.states.split(",") if s]
    K.set_bias_suffix({"final": "", "interim": "_interim", "smoke": "_smoke"}[args.variant])
    K.ensure_dirs()
    t0 = time.time()
    if args.mode == "inspect":
        for st in states:
            log("%s: %s" % (st, json.dumps(k4_inputs_ready(st), ensure_ascii=False)))
        return 0
    if args.mode in ("regression", "all"):
        run_regression(use_cache=not args.no_cache, refresh=args.refresh_cache, states=states)
    if args.mode in ("k6", "all"):
        out = {
            "task": "T4c K6: FSR impact on the biased onia priors, per anchor cell",
            "generated_at_utc": K.utcnow_iso(),
            "script": "code/t4c_k6_run.py --mode %s" % args.mode,
            "variant": args.variant,
            "pipeline_order": K.PIPELINE_ORDER,
            "method": {
                "histogram": "weighted: h = sum(w), bin error sqrt(sum w^2)",
                "fit": ("UNWEIGHTED least squares on the weighted histogram, exactly the "
                        "T4b G4 fit cores (model A: t4_anchorfit.fit_hist with quadratic "
                        "background; model B: Gaussian + linear background); pcov errors"),
                "fit_gate": ("n_eff = (sum w)^2 / sum w^2 >= 200 (G4 used n_window >= 200); "
                             "200 <= n_eff < 2000 flagged low_statistics; fit-method switch "
                             "at sum(w) < 500 mirrors G4 n_window < 500"),
                "fit_degeneracy": ("a converged fit is forced to converged=False with "
                                   "degenerate=True and a reason when sigma <= 0.0006 GeV "
                                   "(0.0005 lower bound), sigma >= 0.59 GeV (0.6 upper "
                                   "bound), mu within 0.002 GeV of the fit-window edge, or "
                                   "fit sigma outside [0.2, 5] x the cell's weighted sigma68 "
                                   "(sparse weighted-histogram spike); Delta and ratios are "
                                   "then null with that reason"),
                "delta": "Delta x/x = (x_FSR - x_noFSR)/x_noFSR with x = mu or sigma",
                "n_window_note": ("n_window_* is the sum of weights in the fit window (not a raw "
                                   "event count); raw counts are n_noFSR/n_FSR"),
                "err_independent": "sqrt(sigma_FSR^2 + sigma_noFSR^2)/|x_noFSR| from fit pcov",
                "err_paired": ("per-batch Delta_b from a fit in each same-seed batch pair, "
                               "std(ddof=1)/sqrt(n_b), requires >= 3 usable batch pairs; null "
                               "when single batches hold too few events (the usual case for K4)"),
                "err_paired_moments": ("per-batch Delta_b from the weighted median and sigma68 "
                                       "of each same-seed batch pair, std(ddof=1)/sqrt(n_b); "
                                       "available even when per-batch fits fail; see cell.moments"),
                "fit_based_paired_min_sumw_per_batch": args.min_sumw_paired,
                "err_paired_bootstrap": ("optional, n_boot=%d: resample the same-seed batch "
                                         "pairs with replacement, sum the per-batch weighted "
                                         "histograms on both sides, refit both sides, "
                                         "err = std(ddof=1) of replicate Delta; this is the "
                                         "fit-level paired error when a single batch holds too "
                                         "few events for a per-batch fit" % args.bootstrap),
                "paired_bootstrap_n_boot": int(args.bootstrap),
                "paired_bootstrap_seed": int(args.bootstrap_seed),
                "anchor_ratio": ("J/psi only: |Delta x/x| / (x_err/x)_anchor, denominator from "
                                 "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/lead_anchor_errors.json"),
                "anchor_ratio_usability": [
                    "anchors_jpsi_v1.csv usable=0",
                    "non-finite anchor error",
                    "rel_sigma_err > 0.25 (anchor sigma unresolved)",
                    "anchor sigma at the fit lower bound (<= 0.0006 GeV)",
                    "anchor mu outside (3.03, 3.16) GeV",
                ],
            },
            "grid": {"eta_edges": ETA_EDGES.tolist(), "pt_edges": PT_EDGES.tolist(),
                     "n_eta": 4, "n_pt": 5, "n_cells": len(CELLS),
                     "note": ("all 20 cells reported; the pt 40-200 GeV column is expected to "
                              "be empty.  T4b G4 reported only ipt=1..4; K6 keeps the full grid "
                              "as required by the taskbook.")},
            "ref_states": {st: {"label": K.REF_STATES[st]["label"],
                                "noFSR": [os.path.relpath(p, ROOT) for p in K.REF_STATES[st]["noFSR"]],
                                "FSR": [os.path.relpath(p, ROOT) for p in K.REF_STATES[st]["FSR"]],
                                "fit_range_GeV": list(K.REF_STATES[st]["region"]["fit"]),
                                "bin_width_MeV": 1000.0 * float(
                                    K.REF_STATES[st]["region"]["m_edges"][1]
                                    - K.REF_STATES[st]["region"]["m_edges"][0])}
                         for st in STATE_ORDER},
            "anchor_errors_json": K.file_record(K.LEAD_ANCHOR_ERRORS, "anchor_errors"),
            "resonances": {},
        }
        fig_dir = (K.FIG_DIR if args.variant == "final"
                   else os.path.join(K.WORK, "figs_%s" % args.variant))
        for st in states:
            log("[%s] K6 ..." % st)
            rec = run_k6_state(st, use_cache=not args.no_cache,
                               refresh=args.refresh_cache,
                               paired=not args.no_paired,
                               min_sumw=args.min_sumw_paired,
                               bootstrap=args.bootstrap,
                               bootstrap_seed=args.bootstrap_seed)
            out["resonances"][st] = rec
            if rec.get("status") == "ok":
                fig = make_figure(st, rec, out_dir=fig_dir)
                rec["figure"] = os.path.relpath(fig, ROOT).replace(os.sep, "/")
            else:
                log("[%s] blocked: %s" % (st, rec.get("reason")))
        ok_states = [s for s in out["resonances"] if out["resonances"][s].get("status") == "ok"]
        out["status"] = ("ok" if len(ok_states) == len(states) else
                         "blocked" if not ok_states else "partial")
        out["timing_s"] = round(time.time() - t0, 1)
        if ok_states:
            out_path = (K.K6_JSON if args.variant == "final"
                        else os.path.join(K.WORK, "K6_%s.json" % args.variant))
            K.write_json(out_path, out)
            log("wrote %s (%s)" % (out_path, out["status"]))
        else:
            K.write_json(os.path.join(K.WORK, "K6_blocked.json"), out)
            log("K4 products not ready; wrote work/t4c_k56_work/K6_blocked.json")
    log("total %.1fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())