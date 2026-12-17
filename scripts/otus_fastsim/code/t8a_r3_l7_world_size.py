# -*- coding: utf-8 -*-
"""T8a-r3 L7: does the world-sample size create the +3% width bias?

Per resonance (jpsi, psi2s) the biased_v1 per-cell effective counts
N_eff (pairs inside the fit window that pass the both-muon acceptance) are
the target statistical sizes.  The world is the Y4.2 V6 embed-truth world
(load_truth -> build_world -> pseudo copy), exactly as in
code/t8a_r3_ladder_onia.py.  The ladder chains O (world + B0 x N_os) and S5
(nominal E: rebuild at m_PDG + kernel redraw + B0 x N_os, acceptance folded
into the event weight, peak-window/sideband weights) are run once with
n_os=200 and coarse per-world-row matrices.  A subsample of world rows is
then obtained exactly by summing the stored per-row contributions of the
selected rows, because every chain random draw is keyed by
(source event key, repetition index, purpose) and the chain weights are
per-row (R18).  For each of 50 repetitions we draw, cell by cell, a
without-replacement subsample whose size follows the biased_v1 N_eff and
refit O and S5.  Reported: the fraction of repetitions with a width bias
rel_sigma >= +3% (merged and per cell), for two size definitions:

  primary   M_c = round(N_eff_c / p_acc)   (S5 folds acceptance into a
            weight, so this reproduces the biased_v1 statistical power)
  secondary M_c = round(N_eff_c)           (literal "same size")

Cells are the source V6 embed-truth cells (the e{i}_p{j} labels of the U4/V2
fits) of each world pair.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

P = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(P, "repo", "src"))

from otus_fastsim.anchors import cells as cellgrid  # noqa: E402
from otus_fastsim.anchors import fit as anchorfit  # noqa: E402
from otus_fastsim.closure.keyed_rng import uniforms  # noqa: E402
from otus_fastsim.closure.keyedchain import run_chain, sample_entries_keyed  # noqa: E402
from otus_fastsim.closure.pseudo import acceptance_mask, load_b0  # noqa: E402
from otus_fastsim.truth.fsr_kernel import FsrKernel  # noqa: E402
from otus_fastsim.truth.rebuild import (  # noqa: E402
    MASSES, kin_from_muons, muons_from_kinematics)

SEED_DERIVED = 20261109        # R7''' default seed; used as the purpose tag
SUBSAMPLE_PURPOSE = SEED_DERIVED
N_OS = 200
CAP_PAD = 60                   # world rows per cell above the largest primary size
VALIDATION_M = 150             # rows per cell in the literal-replay validation
FIT_REGIONS = {"jpsi": "jpsi", "psi2s": "psi2s"}
ONIA = [(i, j) for (i, j) in cellgrid.cells_for("onia")]
ONIA_IDS = [cellgrid.cell_index(i, j) for (i, j) in ONIA]


def log(msg):
    print("[l7 %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ladder():
    path = os.path.join(P, "code", "t8a_r3_ladder_onia.py")
    spec = importlib.util.spec_from_file_location("ladder_onia_l7", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def biased_stats(state, lad):
    """biased_v1 FSR-on sample: per-cell N_eff (window, post-acceptance).

    The window is applied to the dimuon mass m (final-state muons, FSR
    included) with the same half-open convention as the U5 window in the real
    analysis (truth.embed.classify: lo <= m < hi).  m_onium is the onia
    four-vector mass diagnostic, not the analysis observable, so it is unused.
    """
    path = os.path.join(P, "work", "priors", "biased_v1",
                        state + "_fsr_biased_v1.npz")
    d = np.load(path)
    pt1 = d["pt1"].astype(np.float64)
    eta1 = d["eta1"].astype(np.float64)
    pt2 = d["pt2"].astype(np.float64)
    eta2 = d["eta2"].astype(np.float64)
    m = d["m"].astype(np.float64)
    w = d["weight"].astype(np.float64)
    lo, hi, bw = anchorfit.WINDOWS[state]
    acc = acceptance_mask(pt1, eta1, pt2, eta2)
    grid = cellgrid.assign(pt1, eta1, pt2, eta2, apply_muon_selection=True)
    cell = np.where(grid["valid"], grid["cell"], -1)
    cell = np.where(np.isin(cell, np.asarray(ONIA_IDS)), cell, -1)
    inwin = (m >= lo) & (m < hi)
    p_acc = float(np.count_nonzero(acc & inwin)) / float(max(1, np.count_nonzero(inwin)))
    per_cell = {}
    sigma_by_label = lad.load_sigmas(state)[0]
    for label in sorted(sigma_by_label):
        c = lad._label_cell(label)
        sel = (cell == c) & inwin
        ww = w[sel]
        n_eff = float(ww.sum() ** 2 / (ww ** 2).sum()) if ww.size else 0.0
        per_cell[label] = {"cell": int(c), "n_win": int(sel.sum()),
                           "weight_sum": float(ww.sum()), "n_eff": n_eff}
    out = {
        "path": path,
        "n_pairs": int(pt1.size),
        "window": [float(lo), float(hi), float(bw)],
        "acceptance_fraction_in_window": p_acc,
        "in_window_fraction": float(np.count_nonzero(inwin)) / float(pt1.size),
        "per_cell": per_cell,
    }
    del d, pt1, eta1, pt2, eta2, m, w, acc, grid, cell
    gc.collect()
    return out


def build_state_world(lad, state, labels_all, cap, kernel_path):
    cfg = lad.REGIONS[state]
    sigma_by_label, alpha, nn = lad.load_sigmas(state)
    sigma_by_cell = {lad._label_cell(l): float(v) for l, v in sigma_by_label.items()}
    tr, per_cell_truth = lad.load_truth(state, labels_all, cap)
    n = int(tr["ids"].size)
    counts = [int(per_cell_truth[l]) for l in labels_all]
    src_cell = np.repeat(np.asarray([lad._label_cell(l) for l in labels_all],
                                    dtype=np.int64), counts)
    model = load_b0()
    kern = FsrKernel.load(kernel_path, state=cfg["kern"], variant="nominal")
    fb = FsrKernel.load(kernel_path, state=cfg["kern"], variant="single")
    signal_weight = np.ones(n, dtype=np.float64)
    world = lad.build_world(tr["pt1"], tr["eta1"], tr["phi1"], tr["q1"],
                            tr["pt2"], tr["eta2"], tr["phi2"], tr["q2"],
                            signal_weight, tr["keys"], cfg["kern"],
                            kernel=kern, fallback=fb)
    pseudo = lad.pseudo_copy(world["mu1"], world["mu2"], world["q1"], world["q2"],
                             world["keys"], model)
    grid = cellgrid.assign(pseudo["pt1"], pseudo["eta1"], pseudo["pt2"],
                           pseudo["eta2"], apply_muon_selection=False)
    cell_data = np.where(grid["valid"], grid["cell"], -1)
    sigma = lad.sigma_per_pair(cell_data, sigma_by_cell)
    wsb, wres = lad.window_weights(pseudo["mass"], cfg["kern"], sigma,
                                   variant="nominal", mass=cfg["mass"])
    accepted = np.asarray(pseudo["accepted"], dtype=np.float64)
    w5 = accepted * wsb
    kernel_draw = {
        "mode": "redraw",
        "apply": lambda a, b, e: kern.apply_entries(a, b, e),
        "sample": lambda opt, keys, rep: sample_entries_keyed(
            kern, opt, keys, rep, purpose="kernel", fallback=fb),
    }
    # world-cell bookkeeping (documentation only: cells of the world pairs)
    k1w = kin_from_muons(world["mu1"])
    k2w = kin_from_muons(world["mu2"])
    wgrid = cellgrid.assign(k1w["pt"], k1w["eta"], k2w["pt"], k2w["eta"],
                            apply_muon_selection=True)
    wcell = np.where(wgrid["valid"], wgrid["cell"], -1)
    world_cell_counts = {int(c): int(np.count_nonzero(wcell == c)) for c in ONIA_IDS}
    return {
        "cfg": cfg, "tr": tr, "per_cell_truth": counts, "n": n,
        "src_cell": src_cell, "keys": world["keys"], "world": world,
        "pseudo": pseudo, "w5": w5, "wsb": wsb, "wres": wres,
        "accepted": accepted, "alpha": alpha, "nn": nn,
        "kernel_draw": kernel_draw, "kernel_path": kernel_path,
        "world_cell_counts": world_cell_counts,
        "world_window": {"in_peak": int(np.count_nonzero(wres["in_peak"])),
                         "in_sideband": int(np.count_nonzero(wres["in_sideband"]))},
    }


def run_chains(lad, W):
    cfg = W["cfg"]
    edges = lad.window_edges(cfg["fit_region"])
    common = dict(q1=W["world"]["q1"], q2=W["world"]["q2"],
                  keys=W["world"]["keys"], region=cfg["fit_region"],
                  n_os=N_OS, model=load_b0(), chunk=20000,
                  coarse_edges=edges, coarse_bins=edges.size - 1)
    t0 = time.time()
    acc, diag_o = run_chain(mu1=W["world"]["mu1"], mu2=W["world"]["mu2"],
                            weight=np.ones(W["n"], dtype=np.float64),
                            accept=False, kernel=None,
                            **{k: v for k, v in common.items()
                               if k not in ("n_os", "chunk")},
                            n_os=N_OS, chunk=20000)
    wall_o = time.time() - t0
    del acc
    gc.collect()
    log("O chain done in %.1f s" % wall_o)
    t0 = time.time()
    acc, diag_s5 = run_chain(pt1=W["pseudo"]["pt1"], eta1=W["pseudo"]["eta1"],
                             phi1=W["pseudo"]["phi1"], pt2=W["pseudo"]["pt2"],
                             eta2=W["pseudo"]["eta2"], phi2=W["pseudo"]["phi2"],
                             weight=W["w5"], mass=cfg["mass"], accept=False,
                             kernel=W["kernel_draw"], **common)
    wall_s5 = time.time() - t0
    del acc
    gc.collect()
    log("S5 chain done in %.1f s" % wall_s5)
    return diag_o, diag_s5, edges, wall_o, wall_s5


def save_diag(path, W, diag_o, diag_s5, edges):
    np.savez_compressed(
        path,
        n=np.int64(W["n"]), nbins=np.int64(edges.size - 1),
        keys=W["keys"], src_cell=W["src_cell"].astype(np.int32),
        O_rows=diag_o["matrix_rows"].astype(np.int64),
        O_cols=diag_o["matrix_cols"].astype(np.int32),
        O_w=diag_o["matrix_w"].astype(np.float64),
        O_w2=diag_o["matrix_w2"].astype(np.float64),
        S5_rows=diag_s5["matrix_rows"].astype(np.int64),
        S5_cols=diag_s5["matrix_cols"].astype(np.int32),
        S5_w=diag_s5["matrix_w"].astype(np.float64),
        S5_w2=diag_s5["matrix_w2"].astype(np.float64),
        n_entries_O=np.int64(diag_o["n_entries"]),
        n_entries_S5=np.int64(diag_s5["n_entries"]),
        edges=edges.astype(np.float64))


def load_diag(path):
    d = np.load(path)
    out = {"n": int(d["n"]), "nbins": int(d["nbins"]), "keys": d["keys"],
           "src_cell": d["src_cell"].astype(np.int64)}
    for name in ("O", "S5"):
        out[name] = {"rows": d[name + "_rows"], "cols": d[name + "_cols"],
                     "w": d[name + "_w"], "w2": d[name + "_w2"]}
    out["edges"] = d["edges"]
    if "n_entries_O" in d.files:
        out["n_entries"] = {"O": int(d["n_entries_O"]),
                            "S5": int(d["n_entries_S5"])}
    return out


def sub_mask(keys, src_cell, n, target, rep):
    mask = np.zeros(n, dtype=bool)
    for label, spec in target.items():
        c = int(spec["cell"])
        rows = np.flatnonzero(src_cell == c)
        M = int(spec["M"])
        if M <= 0:
            continue
        if M >= rows.size:
            mask[rows] = True
            continue
        s = uniforms(keys[rows], rep, SUBSAMPLE_PURPOSE, 1)[:, 0]
        mask[rows[np.argsort(s, kind="stable")[:M]]] = True
    return mask


def hist_from_diag(diag, mask, nbins):
    mr = mask[diag["rows"]]
    cols = diag["cols"][mr]
    size = cellgrid.N_CELLS * nbins
    c = np.bincount(cols, weights=diag["w"][mr], minlength=size).reshape(
        cellgrid.N_CELLS, nbins)
    v = np.bincount(cols, weights=diag["w2"][mr], minlength=size).reshape(
        cellgrid.N_CELLS, nbins)
    return c, v


def fit_one(counts, sumw2, region, alpha, nn, mode):
    if counts is None or float(np.sum(counts)) == 0.0:
        return None
    try:
        if mode == "nominal":
            r = anchorfit.multi_start(
                anchorfit.fit_weighted_sim, counts, sumw2, region,
                alpha=alpha, n=nn, background="quadratic")
        else:
            r = anchorfit.fit_weighted_sim(
                counts, sumw2, region, alpha=alpha, n=nn,
                background="quadratic", sigma0=0.02)
        return {
            "mu": float(r.params[1]), "sigma": float(r.params[2]),
            "chi2_ndf": float(r.chi2_ndf), "converged": bool(r.converged),
            "objective": float(r.objective),
            "at_bound": {str(k): bool(v) for k, v in r.at_bound.items()},
            "sigma0_best": r.extra.get("sigma0_best"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def merged_fit(hist, ids, region, alpha, nn, mode):
    counts = hist[0][ids].sum(axis=0)
    sumw2 = hist[1][ids].sum(axis=0)
    return fit_one(counts, sumw2, region, alpha, nn, mode)


def dist(values):
    arr = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                     dtype=np.float64)
    if arr.size == 0:
        return {"n_ok": 0}
    return {
        "n_ok": int(arr.size),
        "mean": float(arr.mean()), "sd": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "q16": float(np.quantile(arr, 0.16)), "q84": float(np.quantile(arr, 0.84)),
        "min": float(arr.min()), "max": float(arr.max()),
        "frac_ge_3pct": float(np.mean(arr >= 3.0)),
        "frac_ge_5pct": float(np.mean(arr >= 5.0)),
        "values": [float(v) for v in arr],
    }


def run_state(args, state, lad):
    t_state = time.time()
    t0 = time.time()
    bs = biased_stats(state, lad)
    sigma_by_label, alpha, nn = lad.load_sigmas(state)
    labels_all = sorted(sigma_by_label)
    missing = [l for l in labels_all if l not in bs["per_cell"]]
    if missing:
        raise SystemExit("biased_v1 stats missing cells: %r" % (missing,))
    p_acc = bs["acceptance_fraction_in_window"]
    primary = {l: max(1, int(round(bs["per_cell"][l]["n_eff"] / p_acc))) for l in labels_all}
    secondary = {l: max(1, int(round(bs["per_cell"][l]["n_eff"]))) for l in labels_all}
    cap = max(primary.values()) + CAP_PAD
    log("%s: n_win cells=%d p_acc=%.4f primary_max=%d cap=%d"
        % (state, len(labels_all), p_acc, max(primary.values()), cap))

    diag_path = os.path.join(P, "work", "l7l8", "l7_%s_diag.npz" % state)
    wall = {"biased_stats_s": time.time() - t0}
    t0 = time.time()
    W = build_state_world(lad, state, labels_all, cap, args.kernel)
    wall["build_world_s"] = time.time() - t0
    log("%s: world built n=%d in %.1f s" % (state, W["n"], wall["build_world_s"]))
    reused = False
    if args.resume and os.path.exists(diag_path):
        D = load_diag(diag_path)
        if D["n"] == W["n"]:
            reused = True
            log("%s: reusing stored diag matrices %s" % (state, diag_path))
        else:
            log("%s: stored diag n=%d != world n=%d -> rerun chains"
                % (state, D["n"], W["n"]))
    if not reused:
        diag_o, diag_s5, edges, wall_o, wall_s5 = run_chains(lad, W)
        wall["chain_O_s"] = wall_o
        wall["chain_S5_s"] = wall_s5
        save_diag(diag_path, W, diag_o, diag_s5, edges)
        log("%s: diag saved %s" % (state, diag_path))
        D = {"n": W["n"], "nbins": edges.size - 1, "keys": W["keys"],
             "src_cell": W["src_cell"], "edges": edges,
             "O": {"rows": diag_o["matrix_rows"], "cols": diag_o["matrix_cols"],
                   "w": diag_o["matrix_w"], "w2": diag_o["matrix_w2"]},
             "S5": {"rows": diag_s5["matrix_rows"], "cols": diag_s5["matrix_cols"],
                    "w": diag_s5["matrix_w"], "w2": diag_s5["matrix_w2"]},
             "n_entries": {"O": int(diag_o["n_entries"]),
                           "S5": int(diag_s5["n_entries"])}}
    world_info = {
        "n_pairs": W["n"], "cap_per_cell": cap,
        "per_cell_loaded": dict(zip(labels_all, W["per_cell_truth"])),
        "world_cell_counts": W["world_cell_counts"],
        "world_window": W["world_window"],
        "n_entries": D.get("n_entries"),
        "reused_diag": reused,
    }

    # targets keyed by label with cell
    def targets(sizes):
        return {l: {"M": sizes[l], "cell": bs["per_cell"][l]["cell"]}
                for l in labels_all}

    tgt_primary = targets(primary)
    tgt_secondary = targets(secondary)
    n = D["n"]
    nbins = D["nbins"]
    sizes_summary = {
        "primary": {l: {"M": primary[l], "cell": bs["per_cell"][l]["cell"],
                        "n_eff": bs["per_cell"][l]["n_eff"],
                        "N_eff": bs["per_cell"][l]["n_eff"]} for l in labels_all},
        "secondary": {l: {"M": secondary[l], "cell": bs["per_cell"][l]["cell"],
                          "n_eff": bs["per_cell"][l]["n_eff"]} for l in labels_all},
        "rows_total": n,
        "rows_primary": int(sum(primary.values())),
        "rows_secondary": int(sum(secondary.values())),
        "cap_per_cell": cap,
    }

    # ---- full-sample baseline fits
    mask_all = np.ones(n, dtype=bool)
    _, alpha, nn = lad.load_sigmas(state)
    full = {}
    for name in ("O", "S5"):
        hist = hist_from_diag(D[name], mask_all, nbins)
        full[name] = {
            "nominal": merged_fit(hist, ONIA_IDS, FIT_REGIONS[state], alpha, nn, "nominal"),
            "sigma0_002": merged_fit(hist, ONIA_IDS, FIT_REGIONS[state], alpha, nn, "sigma0_002"),
        }
    full["rel_mu_pct_nominal"] = _rel(full["S5"]["nominal"], full["O"]["nominal"], "mu")
    full["rel_sigma_pct_nominal"] = _rel(full["S5"]["nominal"], full["O"]["nominal"], "sigma")
    full["rel_mu_pct_sigma0_002"] = _rel(full["S5"]["sigma0_002"], full["O"]["sigma0_002"], "mu")
    full["rel_sigma_pct_sigma0_002"] = _rel(full["S5"]["sigma0_002"], full["O"]["sigma0_002"], "sigma")
    log("%s full sample rel_sigma nominal=%.3f%% single-start=%.3f%%"
        % (state, full["rel_sigma_pct_nominal"], full["rel_sigma_pct_sigma0_002"]))

    # ---- 50 repetitions
    reps = {}
    t0 = time.time()
    for size_name, tgt in (("primary", tgt_primary), ("secondary", tgt_secondary)):
        acc_sig = {"nominal": [], "sigma0_002": []}
        acc_mu = {"nominal": [], "sigma0_002": []}
        per_cell = {l: {"nominal": [], "sigma0_002": []} for l in labels_all}
        masks_used = 0
        for rep in range(1, args.n_reps + 1):
            mask = sub_mask(D["keys"], D["src_cell"], n, tgt, rep)
            masks_used += 1
            h_o = hist_from_diag(D["O"], mask, nbins)
            h_e = hist_from_diag(D["S5"], mask, nbins)
            for mode in (("nominal",) if size_name == "secondary" else ("nominal", "sigma0_002")):
                fo = merged_fit(h_o, ONIA_IDS, FIT_REGIONS[state], alpha, nn, mode)
                fe = merged_fit(h_e, ONIA_IDS, FIT_REGIONS[state], alpha, nn, mode)
                rmu, rsig = _rel_pair(fe, fo)
                acc_mu[mode].append(rmu)
                acc_sig[mode].append(rsig)
            if size_name == "primary":
                # per-cell distributions, single-start protocol (cost control)
                for l in labels_all:
                    c = bs["per_cell"][l]["cell"]
                    fo = fit_one(h_o[0][c], h_o[1][c], FIT_REGIONS[state], alpha, nn, "sigma0_002")
                    fe = fit_one(h_e[0][c], h_e[1][c], FIT_REGIONS[state], alpha, nn, "sigma0_002")
                    rmu, rsig = _rel_pair(fe, fo)
                    per_cell[l]["sigma0_002"].append(rsig)
        out = {
            "n_reps": args.n_reps,
            "masks_drawn": masks_used,
            "merged": {"rel_mu_pct": {k: dist(v) for k, v in acc_mu.items()},
                       "rel_sigma_pct": {k: dist(v) for k, v in acc_sig.items()}},
        }
        if size_name == "primary":
            out["per_cell_sigma0_002"] = {
                l: {"cell": bs["per_cell"][l]["cell"],
                    "M": primary[l],
                    "rel_sigma_pct": dist(v["sigma0_002"])}
                for l, v in per_cell.items()}
        reps[size_name] = out
        rs = reps[size_name]["merged"]["rel_sigma_pct"]
        log("%s %s: frac_ge_3pct " % (state, size_name)
            + " ".join("%s=%.3f" % (k, v.get("frac_ge_3pct", float("nan")))
                       for k, v in rs.items()))
    wall["reps_s"] = time.time() - t0

    # ---- validation: literal replay vs subset sum (approximation check)
    validation = None
    if args.validation and state == "jpsi":
        validation = run_validation(lad, state, labels_all, args, wall)

    wall["total_s"] = time.time() - t_state
    return {
        "biased_v1": bs,
        "world": world_info,
        "sample_sizes": sizes_summary,
        "full_sample": full,
        "reps": reps,
        "approximation_check": validation,
        "wall_s": wall,
        "diag_path": diag_path,
    }


def _rel(e, o, key):
    if not e or not o or "error" in e or "error" in o:
        return None
    return 100.0 * (e[key] - o[key]) / o[key] if o[key] else None


def _rel_pair(e, o):
    return _rel(e, o, "mu"), _rel(e, o, "sigma")


def run_validation(lad, state, labels_all, args, wall):
    """Literal re-run of the chains on the selected rows vs subset summation."""
    t0 = time.time()
    cap_v = 200
    W = build_state_world(lad, state, labels_all, cap_v, args.kernel)
    diag_o, diag_s5, edges, _, _ = run_chains_silent(lad, W)
    D = {"n": W["n"], "nbins": edges.size - 1, "keys": W["keys"],
         "src_cell": W["src_cell"],
         "O": {"rows": diag_o["matrix_rows"], "cols": diag_o["matrix_cols"],
               "w": diag_o["matrix_w"], "w2": diag_o["matrix_w2"]},
         "S5": {"rows": diag_s5["matrix_rows"], "cols": diag_s5["matrix_cols"],
                "w": diag_s5["matrix_w"], "w2": diag_s5["matrix_w2"]}}
    _, alpha, nn = lad.load_sigmas(state)
    nbins = D["nbins"]
    checks = []
    tgt = {l: {"M": VALIDATION_M, "cell": lad._label_cell(l)} for l in labels_all}
    for rep in (1, 2):
        mask = sub_mask(D["keys"], D["src_cell"], D["n"], tgt, rep)
        h_sub = {name: hist_from_diag(D[name], mask, nbins) for name in ("O", "S5")}
        # literal chain re-run on the selected rows
        cfg = W["cfg"]
        sel = np.flatnonzero(mask)
        edges_l = lad.window_edges(cfg["fit_region"])
        common_l = dict(q1=W["world"]["q1"][sel], q2=W["world"]["q2"][sel],
                        keys=W["keys"][sel], region=cfg["fit_region"],
                        n_os=N_OS, model=load_b0(), chunk=20000,
                        coarse_edges=edges_l, coarse_bins=edges_l.size - 1)
        mu1_sel = {k: np.asarray(v, dtype=np.float64)[sel]
                   for k, v in W["world"]["mu1"].items()}
        mu2_sel = {k: np.asarray(v, dtype=np.float64)[sel]
                   for k, v in W["world"]["mu2"].items()}
        acc, dl_o = run_chain(mu1=mu1_sel, mu2=mu2_sel,
                              weight=np.ones(sel.size, dtype=np.float64),
                              accept=False, kernel=None,
                              **{k: v for k, v in common_l.items()
                                 if k not in ("n_os", "chunk")},
                              n_os=N_OS, chunk=20000)
        del acc; gc.collect()
        acc, dl_s5 = run_chain(pt1=W["pseudo"]["pt1"][sel], eta1=W["pseudo"]["eta1"][sel],
                               phi1=W["pseudo"]["phi1"][sel], pt2=W["pseudo"]["pt2"][sel],
                               eta2=W["pseudo"]["eta2"][sel], phi2=W["pseudo"]["phi2"][sel],
                               weight=W["w5"][sel], mass=cfg["mass"], accept=False,
                               kernel=W["kernel_draw"], **common_l)
        del acc; gc.collect()
        h_lit = {}
        for name, dl in (("O", dl_o), ("S5", dl_s5)):
            size = cellgrid.N_CELLS * nbins
            c = np.bincount(dl["matrix_cols"], weights=dl["matrix_w"], minlength=size).reshape(
                cellgrid.N_CELLS, nbins)
            v = np.bincount(dl["matrix_cols"], weights=dl["matrix_w2"], minlength=size).reshape(
                cellgrid.N_CELLS, nbins)
            h_lit[name] = (c, v)
        item = {"rep": rep, "rows_selected": int(sel.size)}
        for name in ("O", "S5"):
            diff = h_lit[name][0][ONIA_IDS] - h_sub[name][0][ONIA_IDS]
            item[name + "_max_abs_bin_diff"] = float(np.max(np.abs(diff)))
            item[name + "_sum_diff"] = float(np.sum(diff))
        fo_sub = merged_fit(h_sub["O"], ONIA_IDS, FIT_REGIONS[state], alpha, nn, "sigma0_002")
        fe_sub = merged_fit(h_sub["S5"], ONIA_IDS, FIT_REGIONS[state], alpha, nn, "sigma0_002")
        fo_lit = merged_fit(h_lit["O"], ONIA_IDS, FIT_REGIONS[state], alpha, nn, "sigma0_002")
        fe_lit = merged_fit(h_lit["S5"], ONIA_IDS, FIT_REGIONS[state], alpha, nn, "sigma0_002")
        item["rel_sigma_pct_subset"] = _rel(fe_sub, fo_sub, "sigma")
        item["rel_sigma_pct_literal"] = _rel(fe_lit, fo_lit, "sigma")
        if item["rel_sigma_pct_subset"] is not None and item["rel_sigma_pct_literal"] is not None:
            item["rel_sigma_abs_diff_pp"] = abs(item["rel_sigma_pct_subset"] - item["rel_sigma_pct_literal"])
        else:
            item["rel_sigma_abs_diff_pp"] = None
        checks.append(item)
        log("validation rep %d: max|dcount| O=%.3g S5=%.3g, drel_sigma=%.3g pp"
            % (rep, item["O_max_abs_bin_diff"], item["S5_max_abs_bin_diff"],
               item["rel_sigma_abs_diff_pp"] if item["rel_sigma_abs_diff_pp"] is not None else -1))
    wall["validation_s"] = time.time() - t0
    del W
    gc.collect()
    return {"cap_per_cell": cap_v, "M_per_cell": VALIDATION_M, "n_os": N_OS,
            "checks": checks,
            "definition": "literal run_chain on the selected rows vs summation of the "
                          "stored per-row coarse matrices of the full run",
            "wall_s": wall["validation_s"]}


def run_chains_silent(lad, W):
    """Same chains as run_chains but without the log lines (validation world)."""
    cfg = W["cfg"]
    edges = lad.window_edges(cfg["fit_region"])
    common = dict(q1=W["world"]["q1"], q2=W["world"]["q2"],
                  keys=W["world"]["keys"], region=cfg["fit_region"],
                  n_os=N_OS, model=load_b0(), chunk=20000,
                  coarse_edges=edges, coarse_bins=edges.size - 1)
    acc, diag_o = run_chain(mu1=W["world"]["mu1"], mu2=W["world"]["mu2"],
                            weight=np.ones(W["n"], dtype=np.float64),
                            accept=False, kernel=None,
                            **{k: v for k, v in common.items()
                               if k not in ("n_os", "chunk")},
                            n_os=N_OS, chunk=20000)
    del acc; gc.collect()
    acc, diag_s5 = run_chain(pt1=W["pseudo"]["pt1"], eta1=W["pseudo"]["eta1"],
                             phi1=W["pseudo"]["phi1"], pt2=W["pseudo"]["pt2"],
                             eta2=W["pseudo"]["eta2"], phi2=W["pseudo"]["phi2"],
                             weight=W["w5"], mass=cfg["mass"], accept=False,
                             kernel=W["kernel_draw"], **common)
    del acc; gc.collect()
    return diag_o, diag_s5, edges, None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", default=["jpsi", "psi2s"])
    ap.add_argument("--n-reps", type=int, default=50)
    ap.add_argument("--kernel", default=os.path.join(
        P, "work", "priors", "fsr_v2", "fsr_kernel_v2.npz"))
    ap.add_argument("--out", default=os.path.join(P, "verify", "T8a-r3",
                                                  "L7_world_size.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-validation", dest="validation", action="store_false")
    ap.add_argument("--setup-only", action="store_true")
    ap.set_defaults(validation=True)
    args = ap.parse_args()
    lad = load_ladder()
    t_all = time.time()
    if args.setup_only:
        for state in args.states:
            bs = biased_stats(state, lad)
            p_acc = bs["acceptance_fraction_in_window"]
            pr = {l: max(1, int(round(bs["per_cell"][l]["n_eff"] / p_acc)))
                  for l in sorted(bs["per_cell"])}
            se = {l: max(1, int(round(bs["per_cell"][l]["n_eff"])))
                  for l in sorted(bs["per_cell"])}
            cap = max(pr.values()) + CAP_PAD
            print("%s: n=%d p_acc=%.4f cap=%d primary_sum=%d secondary_sum=%d rows=%d"
                  % (state, bs["n_pairs"], p_acc, cap, sum(pr.values()),
                     sum(se.values()), cap * len(pr)))
            for l in sorted(pr):
                print("   %s cell=%d n_eff=%.1f primary=%d secondary=%d"
                      % (l, bs["per_cell"][l]["cell"], bs["per_cell"][l]["n_eff"],
                         pr[l], se[l]))
            tr, per_cell = lad.load_truth(state, sorted(bs["per_cell"]), cap)
            print("   truth loaded n=%d per_cell_min=%d" % (tr["ids"].size, min(per_cell.values())))
            del tr
            gc.collect()
        return

    out = {
        "task": "T8a-r3",
        "step": "L7 / Y4.2 extra test: world-sample-size artifact",
        "generated_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "approximation": True,
        "definition": {
            "world": "V6 embed-truth world per Y4.2 (load_truth -> build_world -> pseudo_copy), exactly as code/t8a_r3_ladder_onia.py",
            "chains": "ladder O (world + B0 x N_os, no acceptance cut) and S5 (nominal E: pseudo donor rebuilt at m_PDG, kernel redraw per repetition, B0 x N_os, acceptance folded into the event weight, peak-window/sideband weight)",
            "n_os": N_OS,
            "sizes": "per cell of the V6 embed-truth label: primary M=round(N_eff/p_acc), secondary M=round(N_eff); N_eff from biased_v1 FSR-on sample, dimuon mass m inside the V2 window [lo,hi) after acceptance",
            "subsample": "per-cell without-replacement, keyed scores uniforms(event key, rep, purpose=20261109) -> M smallest",
            "fit": "V4 Pearson weighted simulation fit: quadratic background, alpha/n from V2 (jpsi, psi2s); merged = sum over the 12 (11) onia cells; nominal = anchorfit.multi_start(4 starts); sigma0_002 = single start 0.02",
        },
        "approximation_reason": "One literal S5 chain run costs about 10-20 min per resonance at the required world size, so 50 literal runs would cost > 1.5 h (measured single-run wall times are stored per state). The subsample runs are instead obtained by summing the stored per-world-row coarse matrices of one full run, which is exact because every chain random draw is keyed by (source event key, repetition index, purpose) and the chain weights are per-row (R18) - no event is regenerated and no nominal method is changed.",
        "settings": {
            "seed_derived_R7ppp": SEED_DERIVED,
            "subsample_purpose_tag": SUBSAMPLE_PURPOSE,
            "n_os": N_OS,
            "n_reps": args.n_reps,
            "cap_pad": CAP_PAD,
            "kernel": args.kernel,
            "kernel_sha256": sha256_file(args.kernel),
            "states": args.states,
            "skipped_states": {
                "ups1s": "not run: the Lead-approved scope is J/psi and psi(2S); the Upsilon C-onia width bias is +0.64% (N_os=200) and a 50-rep ladder at its N_eff (~2-3.6k per cell) would cost another ~1 h of exclusive heavy-process time",
            },
        },
        "inputs": {},
        "states": {},
        "wall_s_total": None,
        "scripts": {"l7": os.path.abspath(__file__)},
    }
    ipaths = [args.kernel,
              os.path.join(P, "verify", "T8a-r", "V2_alpha_n.json"),
              os.path.join(P, "code", "t8a_r3_ladder_onia.py")]
    for state in args.states:
        ipaths.append(os.path.join(P, "work", "priors", "biased_v1",
                                   state + "_fsr_biased_v1.npz"))
        for label in sorted(lad.load_sigmas(state)[0].keys()):
            root = os.path.join(P, "work", "truth", "embed_v1", state)
            ipaths.append(os.path.join(root, label + "__nominal.npz"))
    out["inputs"] = {p: sha256_file(p) for p in ipaths}

    for state in args.states:
        log("=== state %s ===" % state)
        out["states"][state] = run_state(args, state, lad)
        log("=== state %s done in %.1f s ===" % (state, out["states"][state]["wall_s"]["total_s"]))
        partial = dict(out)
        with open(args.out + ".partial", "w", encoding="utf-8") as f:
            json.dump(partial, f, indent=1, ensure_ascii=False)
    out["wall_s_total"] = time.time() - t_all
    out["scripts"]["l7_sha256"] = sha256_file(os.path.abspath(__file__)) if os.path.exists(os.path.abspath(__file__)) else None
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print("[l7] wrote %s (%.1f s total)" % (args.out, out["wall_s_total"]), flush=True)


if __name__ == "__main__":
    main()
