# -*- coding: utf-8 -*-
"""T8a-r3 Y4.2: onia C-self identity ladder (S0..S6).

Each step changes exactly one thing relative to the previous one; every random
draw is keyed by the source event (R18), histograms are permutation invariant,
and each step stores coarse per-event sum-weight and sum-weight-squared
matrices so that one set of paired event-level bootstrap multiplicities serves
all steps.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import struct
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

P = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(P, "repo", "src"))

from otus_fastsim.anchors import cells as cellgrid  # noqa: E402
from otus_fastsim.anchors import fit as anchorfit  # noqa: E402
from otus_fastsim.closure.chains import ChainAccumulator  # noqa: E402
from otus_fastsim.closure.keyed_rng import event_key  # noqa: E402
from otus_fastsim.closure.keyedchain import (  # noqa: E402
    run_chain, sample_entries_keyed)
from otus_fastsim.closure.ladder import (  # noqa: E402
    background_pairs, build_world, pseudo_copy, window_weights)
from otus_fastsim.closure.pseudo import load_b0  # noqa: E402
from otus_fastsim.truth.fsr_kernel import FsrKernel  # noqa: E402
from otus_fastsim.truth.rebuild import (  # noqa: E402
    MASSES, kin_from_muons, muons_from_kinematics)

CAP_PER_CELL = 3000
N_OS = 200
SEED = 20261110
SEED_BOOT = 20271801
N_BOOT = 100

REGIONS = {
    "jpsi": dict(kern="jpsi", fit_region="jpsi", mass=MASSES["jpsi"], coarse=0.002),
    "psi2s": dict(kern="psi2s", fit_region="psi2s", mass=MASSES["psi2s"], coarse=0.002),
    "ups": dict(kern="ups1s", fit_region="ups", mass=MASSES["ups1s"], coarse=0.005),
}

STEPS = ["S0", "S1", "S2", "S3a", "S3b", "S4", "S5", "S6"]
DESC = {
    "S0": "identity: donor T0 (rebuilt at m_PDG), world kernel entry k_w",
    "S1": "kernel redrawn per repetition (independent draw)",
    "S2": "donor T0 -> T (post-FSR pair), rebuilt at m_PDG, kernel again",
    "S3a": "only pairs whose pseudo-data copy R passes acceptance",
    "S3b": "donor kinematics T -> R (reco)",
    "S4": "only R mass inside the peak window",
    "S5": "add sideband subtraction (= nominal E)",
    "S6": "inject combinatorial background over the whole fit window",
}


def sha_order(shard, row, event_id):
    n = int(np.size(event_id))
    h = np.empty(n, dtype=np.uint64)
    for i in range(n):
        d = hashlib.sha256(struct.pack("<qqq", int(shard[i]), int(row[i]),
                                       int(event_id[i]))).digest()
        h[i] = int.from_bytes(d[:8], "big")
    return np.argsort(h, kind="stable")


def _label_cell(label):
    """'e2_p3' -> D48 cell index ieta*5+ipt."""
    ieta = int(label.split("_")[0][1:])
    ipt = int(label.split("_")[1][1:])
    return cellgrid.cell_index(ieta, ipt)


def load_sigmas(region):
    """Return (label -> sigma GeV, alpha, n) for the usable cells of a region."""
    if region in ("jpsi", "psi2s"):
        v = json.load(open(os.path.join(P, "verify", "T8a-r", "V2_alpha_n.json")))
        cells = v["data_tables"][region]["cells"]
        out = {}
        for label, c in cells.items():
            if not c.get("usable"):
                continue
            p = c["nominal"]["params"]
            out[label] = float(p["sigma"] if isinstance(p, dict) else p[2])
        fin = v["states"][region]["final"]
        return out, float(fin["alpha"]), float(fin["n"])
    u = json.load(open(os.path.join(P, "verify", "T8a", "U4_anchor_fits.json")))
    cells = u["cells"]["ups1s"]
    out = {}
    for label, c in cells.items():
        nom = c["nominal"]
        p, errs = nom["params"], nom.get("errors") or {}
        sig, mu = float(p["sigma_1S"]), float(p["mu_1S"])
        finite = all(np.isfinite(float(errs[k])) for k in errs
                     if errs.get(k) is not None)
        if finite and 0.01 < sig < 0.5 and abs(mu - 9.4603) < 0.1:
            out[label] = sig
    sh = json.load(open(os.path.join(P, "verify", "T8a", "U4_shape_ups1s.json")))
    return out, float(sh["fit"]["alpha"]), float(sh["fit"]["n"])


def load_data_sb(region, labels, bin_width):
    """Data B/S ratio per cell inside the fit window (background / signal)."""
    if region in ("jpsi", "psi2s"):
        v = json.load(open(os.path.join(P, "verify", "T8a-r", "V2_alpha_n.json")))
        cells = v["data_tables"][region]["cells"]
        out = {}
        for label in labels:
            c = cells[label]
            nom = c["nominal"]
            n_win = float(c["n_window"])
            y = nom.get("yields") or {}
            if "signal" in y:
                s_counts = float(y["signal"]) / bin_width
            else:
                p = nom["params"]
                s_counts = (float(p["A"]) * float(p["sigma"])
                            * np.sqrt(2 * np.pi) / bin_width)
            out[label] = max(0.0, (n_win - s_counts) / s_counts) if s_counts > 0 else 0.0
        return out
    u = json.load(open(os.path.join(P, "verify", "T8a", "U4_anchor_fits.json")))
    cells = u["cells"]["ups1s"]
    out = {}
    for label in labels:
        c = cells[label]
        nom = c["nominal"]
        n_win = float(c["n_window"])
        s_counts = float(nom["yields"]["1S"]) / bin_width
        out[label] = max(0.0, (n_win - s_counts) / s_counts) if s_counts > 0 else 0.0
    return out


def load_truth(region, labels, cap):
    root = os.path.join(P, "work", "truth", "embed_v1",
                        "ups1s" if region == "ups" else region)
    cols = {k: [] for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2",
                            "q1", "q2", "shard", "row", "event_id", "weight")}
    per_cell = {}
    for label in labels:
        d = np.load(os.path.join(root, label + "__nominal.npz"))
        w = d["weight"].astype(np.float64)
        keep = np.flatnonzero(w > 0)
        if keep.size > cap:
            order = sha_order(d["shard"][keep], d["row"][keep], d["event_id"][keep])
            keep = keep[order[:cap]]
        per_cell[label] = int(keep.size)
        for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "q2",
                  "shard", "row", "event_id"):
            cols[k].append(d[k][keep])
        cols["weight"].append(w[keep])
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out["ids"] = (out["shard"].astype(np.int64) * 10 ** 15
                  + out["row"].astype(np.int64) * 10 ** 6
                  + out["event_id"].astype(np.int64))
    out["keys"] = event_key(out["ids"])
    return out, per_cell


def sigma_per_pair(cell, sigma_by_cell):
    s = np.full(np.shape(cell), np.nan)
    for c, v in sigma_by_cell.items():
        s[cell == c] = v
    return s


def merged_fit(counts, sumw2, region, alpha, nn, tag, sigma0=None, p0=None):
    if region == "ups":
        if p0 is not None:
            return anchorfit.fit_upsilon_joint(counts, alpha=alpha, n=nn,
                                               sumw2=sumw2, p0=p0, tag=tag)
        starts = (float(sigma0),) if sigma0 is not None else (0.02, 0.05, 0.10, 0.20)
        return anchorfit.multi_start(anchorfit.fit_upsilon_joint, counts,
                                     alpha=alpha, n=nn, sumw2=sumw2,
                                     sigma0s=starts, tag=tag)
    if sigma0 is not None:
        return anchorfit.fit_weighted_sim(counts, sumw2, region, alpha=alpha,
                                          n=nn, background="quadratic",
                                          sigma0=float(sigma0), tag=tag)
    return anchorfit.multi_start(anchorfit.fit_weighted_sim, counts, sumw2,
                                 region, alpha=alpha, n=nn,
                                 background="quadratic",
                                 sigma0s=(0.02, 0.05, 0.10, 0.20), tag=tag)


def peak_width(res, region):
    if region == "ups":
        return float(res.params[3]), float(res.params[4])
    return float(res.params[1]), float(res.params[2])


def window_edges(region):
    lo, hi, bw = anchorfit.WINDOWS[region]
    nb = int(round((hi - lo) / bw))
    return np.linspace(lo, hi, nb + 1)


def ups_slice_indices():
    lo, hi, bw = anchorfit.WINDOWS["ups"]
    slo, shi, sbw = anchorfit.WINDOWS["ups1s"]
    i0 = int(round((slo - lo) / bw))
    i1 = i0 + int(round((shi - slo) / sbw))
    return i0, i1


def merged_hist(acc, region):
    h = acc.histogram()
    ids = [cellgrid.cell_index(i, j) for (i, j) in cellgrid.cells_for(
        "z" if region == "z" else "onia")]
    return np.asarray(h, dtype=np.float64)[ids].sum(axis=0)


def merged_sumw2(acc, region):
    h = acc.sumw2_histogram()
    ids = [cellgrid.cell_index(i, j) for (i, j) in cellgrid.cells_for(
        "z" if region == "z" else "onia")]
    return np.asarray(h, dtype=np.float64)[ids].sum(axis=0)


def fit_counts(counts, sumw2, region, alpha, nn, *, p0=None, sigma0s=None):
    """Merged fit with the V4 Pearson estimator (single CB for Upsilon).

    ``sigma0s`` defaults to the four pre-registered starts; the bootstrap
    passes the nominal width instead (warm start) so that every replica runs
    the same estimator with a single start.
    """
    fit_region = "ups1s" if region == "ups" else region
    if region == "ups":
        i0, i1 = ups_slice_indices()
        counts = np.asarray(counts)[i0:i1]
        sumw2 = np.asarray(sumw2)[i0:i1]
    if p0 is not None:
        return anchorfit.fit_upsilon_joint(counts, alpha=alpha, n=nn,
                                           sumw2=sumw2, fit_range=None,
                                           p0=np.asarray(p0, dtype=np.float64))
    return anchorfit.multi_start(anchorfit.fit_weighted_sim, counts, sumw2,
                                 fit_region, alpha=alpha, n=nn,
                                 background="quadratic",
                                 sigma0s=tuple(sigma0s) if sigma0s
                                 else (0.02, 0.05, 0.10, 0.20))


def peak(mu_sig, region):
    return float(mu_sig[0]), float(mu_sig[1])


def matrix2d(diag, nbins, mult=None):
    """Return the (N_CELLS, nbins) count and sumw2 matrices of one step.

    ``matrix_cols`` store a cell offset (``cell * nbins + bin``), so a flat
    ``bincount`` must be reshaped before the cells are separated.  ``mult`` is
    the per-row bootstrap multiplicity (``None`` = plain histogram).
    """
    cols = diag["matrix_cols"]
    w = diag["matrix_w"]
    w2 = diag["matrix_w2"]
    if mult is not None:
        # One fancy-index copy of mult per step, then the weighted copies;
        # the temporaries are freed as soon as bincount returns.
        m = np.asarray(mult, dtype=np.float64)[diag["matrix_rows"]]
        w = w * m
        w2 = w2 * m
        del m
    size = cellgrid.N_CELLS * nbins
    c = np.bincount(cols, weights=w, minlength=size).reshape(cellgrid.N_CELLS, nbins)
    v = np.bincount(cols, weights=w2, minlength=size).reshape(cellgrid.N_CELLS, nbins)
    return c, v


def merged_hist_from_diag(diag, nbins, ids, mult=None):
    """Sum the per-cell matrix over the region cells."""
    c, v = matrix2d(diag, nbins, mult)
    return c[ids].sum(axis=0), v[ids].sum(axis=0)


def bootstrap_block(*, order, diags, n, n_rows, mu_o, sig_o, rel_mu_map,
                    rel_sigma_map, alpha, nn, fit_region, nbins, ids, n_boot,
                    seed=SEED_BOOT, sigma0s=None):
    """Paired event bootstrap of every ladder step.

    The multiplicity vector is drawn once per replica and applied to all
    steps (paired resampling); the background rows of S6 (rows >= n) keep
    multiplicity one.  Fits that raise are recorded as missing.
    """
    rng = np.random.default_rng(seed)
    acc_mu = {k: [] for k in order}
    acc_sg = {k: [] for k in order}
    for _ in range(n_boot):
        mult = np.ones(n_rows, dtype=np.float64)
        mult[:n] = rng.multinomial(n, np.full(n, 1.0 / n))
        for name in order:
            counts, sumw2 = merged_hist_from_diag(diags[name], nbins, ids, mult)
            try:
                res = fit_counts(counts, sumw2, fit_region, alpha, nn,
                                 sigma0s=sigma0s)
                acc_mu[name].append(100.0 * (res.params[1] - mu_o) / mu_o)
                acc_sg[name].append(100.0 * (res.params[2] - sig_o) / sig_o)
            except Exception:  # noqa: BLE001 - bootstrap failures stay missing
                acc_mu[name].append(np.nan)
                acc_sg[name].append(np.nan)
    boot = {}
    for name in order:
        arr_mu = np.asarray(acc_mu[name], dtype=np.float64)
        arr_sg = np.asarray(acc_sg[name], dtype=np.float64)
        ok = np.isfinite(arr_mu) & np.isfinite(arr_sg)
        boot[name] = {
            "n_ok": int(ok.sum()),
            "rel_mu_mean_pct": float(np.mean(arr_mu[ok])) if ok.any() else None,
            "rel_mu_sd_pct": float(np.std(arr_mu[ok], ddof=1)) if ok.sum() > 1 else None,
            "rel_mu_q16": float(np.quantile(arr_mu[ok], 0.16)) if ok.any() else None,
            "rel_mu_q84": float(np.quantile(arr_mu[ok], 0.84)) if ok.any() else None,
            "rel_sigma_mean_pct": float(np.mean(arr_sg[ok])) if ok.any() else None,
            "rel_sigma_sd_pct": float(np.std(arr_sg[ok], ddof=1)) if ok.sum() > 1 else None,
            "rel_sigma_q16": float(np.quantile(arr_sg[ok], 0.16)) if ok.any() else None,
            "rel_sigma_q84": float(np.quantile(arr_sg[ok], 0.84)) if ok.any() else None,
        }
        if name != "O":
            idx = order.index(name)
            prev = order[idx - 1]
            dm = np.asarray(acc_mu[name]) - np.asarray(acc_mu[prev])
            ds = np.asarray(acc_sg[name]) - np.asarray(acc_sg[prev])
            okd = np.isfinite(dm) & np.isfinite(ds)
            boot[name]["delta_mu_pct"] = rel_mu_map[name] - rel_mu_map[prev]
            boot[name]["delta_sigma_pct"] = rel_sigma_map[name] - rel_sigma_map[prev]
            boot[name]["delta_mu_sd_pct"] = float(np.std(dm[okd], ddof=1)) if okd.sum() > 1 else None
            boot[name]["delta_sigma_sd_pct"] = float(np.std(ds[okd], ddof=1)) if okd.sum() > 1 else None
            boot[name]["previous"] = prev
    return boot


def save_diag(path, order, steps, n, nbins, ids):
    payload = {"nbins": np.int64(nbins), "ids": np.asarray(ids, dtype=np.int64),
               "n": np.int64(n), "order": ",".join(order)}
    for name in order:
        d = steps[name]["diag"]
        payload[name + "__rows"] = np.asarray(d["matrix_rows"], dtype=np.int64)
        payload[name + "__cols"] = np.asarray(d["matrix_cols"], dtype=np.int64)
        payload[name + "__w"] = np.asarray(d["matrix_w"], dtype=np.float64)
        payload[name + "__w2"] = np.asarray(d["matrix_w2"], dtype=np.float64)
        payload[name + "__n_bg_rows"] = np.int64(d.get("n_bg_rows", 0))
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    np.savez(path, **payload)


def load_diag(path):
    with np.load(path, allow_pickle=False) as z:
        nbins = int(z["nbins"])
        ids = np.asarray(z["ids"], dtype=np.int64)
        n = int(z["n"])
        order = [s for s in str(z["order"]).split(",") if s]
        diags = {}
        for name in order:
            # int32 keeps the row/column indices (row < 2^31, col < 20*nbins) and
            # halves the resident size of the per-step matrices on reload.
            diags[name] = {"matrix_rows": np.asarray(z[name + "__rows"], dtype=np.int32),
                           "matrix_cols": np.asarray(z[name + "__cols"], dtype=np.int32),
                           "matrix_w": np.asarray(z[name + "__w"], dtype=np.float64),
                           "matrix_w2": np.asarray(z[name + "__w2"], dtype=np.float64),
                           "n_bg_rows": int(z[name + "__n_bg_rows"])}
    return diags, order, n, nbins, ids


def run(args):
    t_start = time.time()
    region = args.region
    cfg = REGIONS[region]
    labels_all = sorted(set(load_sigmas(region)[0]))
    sigma_by_label, alpha, nn = load_sigmas(region)
    sigma_by_cell = {_label_cell(label): float(v)
                     for label, v in sigma_by_label.items()}
    tr, per_cell = load_truth(region, labels_all, args.cap)
    n = int(tr["ids"].size)
    signal_weight = np.ones(n, dtype=np.float64)

    model = load_b0()
    kpath = args.kernel
    kern = FsrKernel.load(kpath, state=cfg["kern"], variant="nominal")
    fb = FsrKernel.load(kpath, state=cfg["kern"], variant="single")

    world = build_world(tr["pt1"], tr["eta1"], tr["phi1"], tr["q1"],
                        tr["pt2"], tr["eta2"], tr["phi2"], tr["q2"],
                        signal_weight, tr["keys"], cfg["kern"],
                        kernel=kern, fallback=fb)
    pseudo = pseudo_copy(world["mu1"], world["mu2"], world["q1"], world["q2"],
                         world["keys"], model)

    grid = cellgrid.assign(pseudo["pt1"], pseudo["eta1"], pseudo["pt2"],
                           pseudo["eta2"], apply_muon_selection=False)
    cell_data = np.where(grid["valid"], grid["cell"], -1)
    sigma = sigma_per_pair(cell_data, sigma_by_cell)
    wsb, wres = window_weights(pseudo["mass"], cfg["kern"], sigma,
                              variant="nominal", mass=cfg["mass"])
    accepted = np.asarray(pseudo["accepted"], dtype=np.float64)

    kernel_world = {"mode": "world", "entries": world["entries"],
                    "apply": lambda a, b, e: kern.apply_entries(a, b, e),
                    "sample": lambda opt, keys, rep: sample_entries_keyed(
                        kern, opt, keys, rep, purpose="kernel",
                        fallback=fb)}
    kernel_draw = {"mode": "redraw",
                   "apply": lambda a, b, e: kern.apply_entries(a, b, e),
                   "sample": lambda opt, keys, rep: sample_entries_keyed(
                       kern, opt, keys, rep, purpose="kernel",
                       fallback=fb)}

    edges = window_edges(cfg["fit_region"])
    common = dict(q1=world["q1"], q2=world["q2"], keys=world["keys"],
                  region=cfg["fit_region"], n_os=args.n_os, model=model,
                  chunk=args.chunk, coarse_edges=edges, coarse_bins=edges.size - 1)

    k1w = kin_from_muons(world["mu1"])
    k2w = kin_from_muons(world["mu2"])

    steps = {}

    def store(name, acc, diag, weight):
        # The accumulator is only used to build diag["matrix_*"]; keeping it
        # alive for every step costs about 1.3 GB on the 12-cell ladders, so
        # drop it here (the driver never reads steps[*]["acc"]).
        steps[name] = {"diag": diag, "weight": weight}
        del acc
        gc.collect()

    acc, diag = run_chain(mu1=world["mu1"], mu2=world["mu2"],
                          weight=signal_weight, accept=False, kernel=None,
                          **{k: v for k, v in common.items() if k not in ("n_os", "chunk")},
                          n_os=args.n_os, chunk=args.chunk)
    store("O", acc, diag, signal_weight)

    acc, diag = run_chain(pt1=tr["pt1"], eta1=tr["eta1"], phi1=tr["phi1"],
                          pt2=tr["pt2"], eta2=tr["eta2"], phi2=tr["phi2"],
                          weight=signal_weight, mass=cfg["mass"],
                          accept=False, kernel=kernel_world, **common)
    store("S0", acc, diag, signal_weight)

    acc, diag = run_chain(pt1=tr["pt1"], eta1=tr["eta1"], phi1=tr["phi1"],
                          pt2=tr["pt2"], eta2=tr["eta2"], phi2=tr["phi2"],
                          weight=signal_weight, mass=cfg["mass"],
                          accept=False, kernel=kernel_draw, **common)
    store("S1", acc, diag, signal_weight)

    acc, diag = run_chain(pt1=k1w["pt"], eta1=k1w["eta"], phi1=k1w["phi"],
                          pt2=k2w["pt"], eta2=k2w["eta"], phi2=k2w["phi"],
                          weight=signal_weight, mass=cfg["mass"],
                          accept=False, kernel=kernel_draw, **common)
    store("S2", acc, diag, signal_weight)

    w3a = signal_weight * accepted
    acc, diag = run_chain(pt1=k1w["pt"], eta1=k1w["eta"], phi1=k1w["phi"],
                          pt2=k2w["pt"], eta2=k2w["eta"], phi2=k2w["phi"],
                          weight=w3a, mass=cfg["mass"],
                          accept=False, kernel=kernel_draw, **common)
    store("S3a", acc, diag, w3a)

    w3b = signal_weight * accepted
    acc, diag = run_chain(pt1=pseudo["pt1"], eta1=pseudo["eta1"],
                          phi1=pseudo["phi1"], pt2=pseudo["pt2"],
                          eta2=pseudo["eta2"], phi2=pseudo["phi2"],
                          weight=w3b, mass=cfg["mass"],
                          accept=False, kernel=kernel_draw, **common)
    store("S3b", acc, diag, w3b)

    w4 = w3b * wres["in_peak"].astype(np.float64)
    acc, diag = run_chain(pt1=pseudo["pt1"], eta1=pseudo["eta1"],
                          phi1=pseudo["phi1"], pt2=pseudo["pt2"],
                          eta2=pseudo["eta2"], phi2=pseudo["phi2"],
                          weight=w4, mass=cfg["mass"],
                          accept=False, kernel=kernel_draw, **common)
    store("S4", acc, diag, w4)

    w5 = w3b * wsb
    acc, diag = run_chain(pt1=pseudo["pt1"], eta1=pseudo["eta1"],
                          phi1=pseudo["phi1"], pt2=pseudo["pt2"],
                          eta2=pseudo["eta2"], phi2=pseudo["phi2"],
                          weight=w5, mass=cfg["mass"],
                          accept=False, kernel=kernel_draw, **common)
    store("S5", acc, diag, w5)

    # S6: add a combinatorial background template over the whole fit window.
    if args.s6:
        lo_w, hi_w, bw_w = anchorfit.WINDOWS[cfg["fit_region"]]
        n_bg_target = int(round(args.s6_fraction * n))
        bg = background_pairs(world["mu1"], world["mu2"], world["q1"],
                              world["q2"], world["keys"], cfg["kern"],
                              np.random.default_rng(args.seed_bg),
                              n_bg_target, mass_lo=lo_w, mass_hi=hi_w)
        bg_grid = cellgrid.assign(bg["pt1"], bg["eta1"], bg["pt2"],
                                  bg["eta2"], apply_muon_selection=False)
        bg_cell = np.where(bg_grid["valid"], bg_grid["cell"], -1)
        bg_sigma = sigma_per_pair(bg_cell, sigma_by_cell)
        bg_wsb, bg_res = window_weights(bg["mass"], cfg["kern"], bg_sigma,
                                        variant="nominal", mass=cfg["mass"])
        by_cell_bs = load_data_sb(cfg["kern"], labels_all, bw_w)
        sel_cell = np.where(cell_data >= 0, cell_data, -1)
        scale = np.zeros(bg["mass"].size, dtype=np.float64)
        target_by_cell = {}
        for label in labels_all:
            c = cellgrid.cell_index(int(label.split("_")[0][1:]),
                                    int(label.split("_")[1][1:]))
            sig_w = float(np.sum(w5[(sel_cell == c) & (w5 > 0)]))
            n_peak_bg = float(np.sum((bg_cell == c) & bg_res["in_peak"]))
            target = float(by_cell_bs.get(label, 0.0)) * sig_w
            target_by_cell[label] = {"sig_weight": sig_w,
                                     "b_over_s": float(by_cell_bs.get(label, 0.0)),
                                     "target_bg_weight": target,
                                     "n_peak_bg": n_peak_bg,
                                     "scale": (target / n_peak_bg) if n_peak_bg > 0 else 0.0}
            if n_peak_bg > 0:
                scale[bg_cell == c] = target / n_peak_bg
        w6_bg = bg_wsb * scale
        acc_bg, diag_bg = run_chain(pt1=bg["pt1"], eta1=bg["eta1"],
                                    phi1=bg["phi1"], pt2=bg["pt2"],
                                    eta2=bg["eta2"], phi2=bg["phi2"],
                                    q1=bg["q1"], q2=bg["q2"],
                                    weight=w6_bg, keys=bg["keys"], mass=cfg["mass"],
                                    accept=False, kernel=kernel_draw,
                                    region=cfg["fit_region"], n_os=args.n_os,
                                    model=model, chunk=args.chunk,
                                    coarse_edges=edges,
                                    coarse_bins=edges.size - 1)
        d5, db = steps["S5"]["diag"], diag_bg
        diag6 = {
            "matrix_rows": np.concatenate([d5["matrix_rows"], db["matrix_rows"] + n]),
            "matrix_cols": np.concatenate([d5["matrix_cols"], db["matrix_cols"]]),
            "matrix_w": np.concatenate([d5["matrix_w"], db["matrix_w"]]),
            "matrix_w2": np.concatenate([d5["matrix_w2"], db["matrix_w2"]]),
            "matrix_nbins": int(d5["matrix_nbins"]),
            "n_entries": int(d5["n_entries"] + db["n_entries"]),
            "n_fallback_bin": int(d5["n_fallback_bin"] + db["n_fallback_bin"]),
            "n_bg_rows": int(bg["mass"].size),
            "bg_target_by_cell": target_by_cell,
        }
        steps["S6"] = {"diag": diag6,
                       "weight": np.concatenate([w5, w6_bg]),
                       "n_signal_rows": n}

    # ---------- nominal fits ----------
    order = [s for s in ("O", "S0", "S1", "S2", "S3a", "S3b", "S4", "S5", "S6")
             if s in steps]
    nbins = int(edges.size - 1)
    ids = [cellgrid.cell_index(i, j) for (i, j) in cellgrid.cells_for("onia")]
    ids_arr = np.asarray(ids, dtype=np.int64)

    def hist2d(name):
        return merged_hist_from_diag(steps[name]["diag"], nbins, ids_arr)

    h2d = {name: hist2d(name) for name in order}
    fits = {}
    for name in order:
        counts, sumw2 = h2d[name]
        res = fit_counts(counts, sumw2, cfg["fit_region"], alpha, nn)
        fits[name] = {"mu": float(res.params[1]), "sigma": float(res.params[2]),
                      "converged": bool(res.converged),
                      "at_bound": {str(k): bool(v) for k, v in res.at_bound.items()},
                      "chi2_ndf": float(res.chi2_ndf),
                      "objective": float(res.objective),
                      "counts": counts, "sumw2": sumw2}

    mu_o, sig_o = fits["O"]["mu"], fits["O"]["sigma"]
    for name in order:
        fits[name]["rel_mu_pct"] = 100.0 * (fits[name]["mu"] - mu_o) / mu_o
        fits[name]["rel_sigma_pct"] = 100.0 * (fits[name]["sigma"] - sig_o) / sig_o

    # ---------- identity checks ----------
    def hdiff(a, b):
        ha = h2d[a][0]
        hb = h2d[b][0]
        return float(np.max(np.abs(ha - hb))), int(np.count_nonzero(ha != hb))

    id_vo = hdiff("S0", "O")
    id_kin = None

    # ---------- per-cell tables ----------
    per_cell_out = {}
    for name in order:
        h_all, v_all = matrix2d(steps[name]["diag"], nbins)
        cells_out = {}
        for label in labels_all:
            c = _label_cell(label)
            if h_all[c].sum() == 0 and v_all[c].sum() == 0:
                continue
            res = fit_counts(h_all[c], v_all[c], cfg["fit_region"], alpha, nn)
            cells_out[label] = {"mu": float(res.params[1]),
                                "sigma": float(res.params[2]),
                                "converged": bool(res.converged)}
        per_cell_out[name] = cells_out

    # ---------- paired event bootstrap ----------
    if args.save_diag:
        save_diag(args.save_diag, order, steps, n, nbins, ids_arr)
        print("saved diag", args.save_diag, flush=True)
    boot = None
    if args.n_boot > 0:
        n_rows = n + (int(steps["S6"]["diag"].get("n_bg_rows", 0))
                      if "S6" in steps else 0)
        boot = bootstrap_block(
            order=order,
            diags={name: steps[name]["diag"] for name in order},
            n=n, n_rows=n_rows, mu_o=mu_o, sig_o=sig_o,
            rel_mu_map={k: fits[k]["rel_mu_pct"] for k in order},
            rel_sigma_map={k: fits[k]["rel_sigma_pct"] for k in order},
            alpha=alpha, nn=nn, fit_region=cfg["fit_region"],
            nbins=nbins, ids=ids_arr, n_boot=args.n_boot,
            sigma0s=(sig_o,))
        print("bootstrap done", flush=True)

    # ---------- assemble ----------
    out = {
        "task": "T8a-r3",
        "step": "Y4.2",
        "region": region,
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "args": {"cap_per_cell": int(args.cap), "n_os": int(args.n_os),
                 "n_boot": int(args.n_boot), "s6": bool(args.s6),
                 "s6_fraction": float(args.s6_fraction),
                 "kernel": os.path.abspath(kpath), "tag": args.tag},
        "seeds": {"event_keyed_purposes": ["world_kernel", "kernel",
                                          "b0_mu1", "b0_mu2"],
                  "bootstrap": SEED_BOOT, "background": int(args.seed_bg),
                  "default": SEED},
        "estimator": {"statistic": "pearson (V4)",
                      "fit_region": cfg["fit_region"],
                      "alpha": float(alpha), "n": float(nn),
                      "n_os": int(args.n_os),
                      "bin_width": float(anchorfit.WINDOWS[cfg["fit_region"]][2])},
        "truth": {"n_pairs": n, "per_cell": per_cell,
                  "labels": labels_all,
                  "n_fallback_world_entries": int(world["n_fallback"])},
        "identity": {"S0_vs_O_max_abs_bin_diff": id_vo[0],
                     "S0_vs_O_n_bins_differing": id_vo[1],
                     "S0_vs_O_mu_diff_meV": 1e3 * (fits["S0"]["mu"] - mu_o),
                     "S0_vs_O_sigma_diff_meV": 1e3 * (fits["S0"]["sigma"] - sig_o)},
        "window": {"in_peak": int(wres["in_peak"].sum()),
                   "in_sideband": int(wres["in_sideband"].sum()),
                   "accepted": int(pseudo["accepted"].sum()),
                   "n": n},
        "steps": {},
        "per_cell": per_cell_out,
        "bootstrap": boot,
        "wall_s": float(time.time() - t_start),
    }
    for name in order:
        f = fits[name]
        out["steps"][name] = {
            "desc": DESC.get(name, "O chain (T -> B0 x N_os)"),
            "n_entries": int(steps[name]["diag"]["n_entries"]),
            "mu_MeV": 1e3 * f["mu"],
            "sigma_MeV": 1e3 * f["sigma"],
            "converged": f["converged"],
            "at_bound": f["at_bound"],
            "chi2_ndf": f["chi2_ndf"],
            "objective": f["objective"],
            "rel_mu_pct": f["rel_mu_pct"],
            "rel_sigma_pct": f["rel_sigma_pct"],
            "hist_sum": float(np.sum(f["counts"])),
        }
    if "S6" in steps:
        out["s6"] = {label: v for label, v in
                     steps["S6"]["diag"]["bg_target_by_cell"].items()}
    return out


def run_bootstrap_from_file(args):
    """Bootstrap-only pass over a saved diag file (see --save-diag).

    The nominal JSON supplies the reference fit (O step) and the per-step
    relative values; the diag file supplies the row weights.  This split
    exists because the chain part is cheap and the 100-replica fits are not,
    and because the first bootstrap implementation used flat bin indices
    instead of the cell-offset columns (fixed 2026-11-08 02:2x local).
    """
    t0 = time.time()
    diags, order, n, nbins, ids = load_diag(args.boot_from)
    with open(args.bootstrap_of, encoding="utf-8") as fh:
        nom = json.load(fh)
    steps = nom["steps"]
    order = [s for s in order if s in steps]
    diags = {k: diags[k] for k in order}
    mu_o = float(steps["O"]["mu_MeV"]) / 1e3
    sig_o = float(steps["O"]["sigma_MeV"]) / 1e3
    n_rows = n + (diags["S6"]["n_bg_rows"] if "S6" in diags else 0)
    boot = bootstrap_block(
        order=order, diags=diags, n=n, n_rows=n_rows, mu_o=mu_o, sig_o=sig_o,
        rel_mu_map={k: float(steps[k]["rel_mu_pct"]) for k in order},
        rel_sigma_map={k: float(steps[k]["rel_sigma_pct"]) for k in order},
        alpha=float(nom["estimator"]["alpha"]),
        nn=float(nom["estimator"]["n"]),
        fit_region=nom["estimator"]["fit_region"],
        nbins=nbins, ids=ids, n_boot=args.n_boot, sigma0s=(sig_o,))
    out = {
        "task": "T8a-r3",
        "step": "Y4.2-bootstrap",
        "region": nom["region"],
        "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "inputs": {"diag": os.path.abspath(args.boot_from),
                   "nominal": os.path.abspath(args.bootstrap_of)},
        "args": {"n_boot": int(args.n_boot), "n": int(n), "n_rows": int(n_rows),
                 "cap_per_cell": int(nom["args"]["cap_per_cell"]),
                 "n_os": int(nom["args"]["n_os"]),
                 "sigma0_warm_start_GeV": float(sig_o)},
        "seeds": {"bootstrap": SEED_BOOT},
        "fix": {"cell_offset_columns": True,
                "note": ("bootstrap counts are now built with"
                         " merged_hist_from_diag (reshape N_CELLS x nbins);"
                         " the 02:00 run used flat bin indices and fitted an"
                         " empty cell block"),
                "warm_start_sigma0": True},
        "bootstrap": boot,
        "wall_s": float(time.time() - t0),
    }
    for name in order:
        b = boot[name]
        print("%-4s n_ok=%d rel_sigma=%+.3f%% +- %.3f%%"
              % (name, b["n_ok"], b["rel_sigma_mean_pct"] or 0.0,
                 b["rel_sigma_sd_pct"] or 0.0), flush=True)
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--region", required=True, choices=sorted(REGIONS))
    ap.add_argument("--cap", type=int, default=CAP_PER_CELL)
    ap.add_argument("--n-os", type=int, default=N_OS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--kernel", default=os.path.join(
        P, "work", "priors", "fsr_v2", "fsr_kernel_v2.npz"))
    ap.add_argument("--s6", action="store_true")
    ap.add_argument("--s6-fraction", type=float, default=1.0)
    ap.add_argument("--seed-bg", type=int, default=SEED)
    ap.add_argument("--tag", default="nominal")
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-diag", default=None)
    ap.add_argument("--boot-from", default=None)
    ap.add_argument("--bootstrap-of", default=None)
    ap.add_argument("--merge-into", default=None)
    args = ap.parse_args()
    if args.boot_from:
        if not args.bootstrap_of:
            ap.error("--boot-from requires --bootstrap-of")
        out = run_bootstrap_from_file(args)
        path = args.out or os.path.join(
            P, "verify", "T8a-r3",
            "Y4_ladder_%s_%s.bootstrap.json" % (out["region"], args.tag))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1)
        print("wrote", path)
        if args.merge_into:
            with open(args.merge_into, encoding="utf-8") as fh:
                merged = json.load(fh)
            merged["bootstrap"] = out["bootstrap"]
            merged["bootstrap_meta"] = {
                "generated_at_local": out["generated_at_local"],
                "diag": out["inputs"]["diag"],
                "n_boot": out["args"]["n_boot"],
                "seed": SEED_BOOT,
                "cell_offset_columns": True,
                "warm_start_sigma0_GeV": float(out["args"]["sigma0_warm_start_GeV"]),
                "standalone": os.path.abspath(path),
            }
            tmp = args.merge_into + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(merged, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, args.merge_into)
            print("merged bootstrap into", args.merge_into)
        return
    out = run(args)
    path = args.out or os.path.join(P, "verify", "T8a-r3",
                                    "Y4_ladder_%s_%s.json" % (args.region, args.tag))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", path)
    for name in ("O", "S0", "S1", "S2", "S3a", "S3b", "S4", "S5", "S6"):
        if name in out["steps"]:
            s = out["steps"][name]
            print("%-4s rel_mu=%+.4f%% rel_sigma=%+.4f%% mu=%.2f sig=%.2f chi2/ndf=%.2f"
                  % (name, s["rel_mu_pct"], s["rel_sigma_pct"], s["mu_MeV"],
                     s["sigma_MeV"], s["chi2_ndf"]))


if __name__ == "__main__":
    main()