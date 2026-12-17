"""H4: evaluate B0Gauss on sim12353_muons_v1 val (cut B) with the full metric suite.

Stages (cache under verify/T6/cache_h4):
  sample  -> load val rows, sample B0 once (seed 20261106), compute residuals/cells, cache npz
  metrics -> compare_cells on D4, zero reference (halves + 50 event bootstrap), 20k-point MMD check,
             fine-grid profiles, two-muon pair metrics; writes H4_b0_val_metrics.json + H4_cell_summary_40.csv
  figures -> fig_H4_phi_profiles.png, fig_H4_tails.png (needs cache + json)

Usage:
  python code/t6_h4_eval.py --stage all
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")))

from otus_fastsim import paths  # noqa: E402
import otus_fastsim.metrics as M  # noqa: E402

SEED = 20261106
DATASET = "sim12353_muons_v1"
GRID_D4 = M.GRID_D4
GRID_FINE = M.GRID_FINE
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6"
CACHE = VERIFY / "cache_h4"
PARAMS = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0_gauss_params_v1.json"
N_BOOT = 50
MMD_POINTS = 5000
MMD_POINTS_ROBUST = 20000
N_PHI_BINS = 12

COLS = [
    "split", "pass_dxy", "gen_pt", "gen_eta", "gen_phi", "gen_charge",
    "reco_pt", "reco_eta", "reco_phi", "run", "luminosityBlock", "event",
    "muon_index", "other_muon_index", "nMuon",
]


def log(msg: str) -> None:
    print("[h4 %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(jsonable(payload), fh, ensure_ascii=False, indent=1, sort_keys=False)
        fh.write("\n")
    log("wrote %s" % path.relative_to(ROOT))


def sha256_of(path: Path) -> str:
    return paths.sha256_file(path)


def git_commit() -> str:
    try:
        from otus_fastsim.export import git_commit as _gc
        return _gc()
    except Exception as exc:  # pragma: no cover
        return "unknown (%s)" % exc


def load_val_rows(dataset: str) -> dict:
    ddir = paths.dataset_dir(dataset)
    parts = sorted(ddir.glob("part-*.npz"))
    if not parts:
        raise FileNotFoundError("no shards under %s" % ddir)
    chunks = {c: [] for c in COLS}
    offsets = [0]
    for part in parts:
        with np.load(part) as z:
            sel = z["split"] == 1
            if not sel.any():
                continue
            for c in COLS:
                chunks[c].append(np.asarray(z[c][sel]))
            offsets.append(offsets[-1] + int(sel.sum()))
    rows = {c: np.concatenate(v) if v else np.empty(0) for c, v in chunks.items()}
    rows["_offsets"] = np.asarray(offsets, dtype=np.int64)
    log("val rows: %d (from %d shards)" % (len(rows["gen_pt"]), len(parts)))
    return rows


def event_keys(rows: dict) -> np.ndarray:
    run = rows["run"].astype(np.int64)
    lumi = rows["luminosityBlock"].astype(np.int64)
    ev = rows["event"].astype(np.int64)
    n = len(ev)
    brk = np.ones(n, dtype=bool)
    if n > 1:
        brk[1:] = (ev[1:] != ev[:-1]) | (run[1:] != run[:-1]) | (lumi[1:] != lumi[:-1])
    for off in rows["_offsets"][1:-1]:
        if 0 < int(off) < n:
            brk[int(off)] = True
    ids = np.cumsum(brk) - 1
    keys = np.zeros(n, dtype=np.int64)
    keys[:] = ids
    return keys


def cells_of(pt, eta, q, grid):
    fn = getattr(M, "cell_index", None)
    if fn is not None:
        return np.asarray(fn(pt, eta, q, grid), dtype=np.int64)
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    q = np.asarray(q)
    eta_edges = np.asarray(grid.eta_edges, dtype=np.float64)
    pt_edges = np.asarray(grid.pt_edges, dtype=np.float64)
    eta_bin = np.searchsorted(eta_edges[1:-1], np.abs(eta), side="right")
    pt_bin = np.searchsorted(pt_edges[1:-1], pt, side="right")
    outside = (np.abs(eta) >= eta_edges[-1]) | (pt < pt_edges[0]) | (pt >= pt_edges[-1])
    cell = (eta_bin * grid.n_pt + pt_bin) * 2 + np.where(q > 0, 0, 1)
    return np.where(outside, grid.outside_index, cell).astype(np.int64)


def load_b0(params_path: Path):
    from otus_fastsim.models.b0_gauss import from_params_json  # type: ignore
    return from_params_json(str(params_path))


def sample_model(model, rows: dict, seed: int) -> dict:
    import torch

    n = len(rows["gen_pt"])
    g = torch.Generator()
    g.manual_seed(int(seed))
    z = torch.randn((n, 3), generator=g, dtype=torch.float32)
    q = torch.from_numpy(rows["gen_charge"].astype(np.int8))
    pt = torch.from_numpy(rows["gen_pt"].astype(np.float32))
    eta = torch.from_numpy(rows["gen_eta"].astype(np.float32))
    phi = torch.from_numpy(rows["gen_phi"].astype(np.float32))
    model = model.float().eval()
    with torch.no_grad():
        out = model(q, pt, eta, phi, z)
    return {k: np.asarray(v.detach().cpu().numpy()) for k, v in out.items()}


def build_pairs(rows: dict, event: np.ndarray) -> dict:
    """Pair muons inside events with exactly two selected muons (other_muon_index != -1).

    Returns compact-pair indices over the *filtered* row set (caller maps masks).
    """
    mi = rows["muon_index"].astype(np.int64)
    oi = rows["other_muon_index"].astype(np.int64)
    key = event * 32 + mi
    order = np.argsort(key, kind="stable")
    sorted_keys = key[order]
    starts = np.searchsorted(sorted_keys, event * 32, side="left")
    has = oi >= 0
    rows_i = np.where(has)[0]
    if rows_i.size == 0:
        return {"i": np.empty(0, np.int64), "j": np.empty(0, np.int64), "n_events_with_pair": 0}
    query = event[rows_i] * 32 + oi[rows_i]
    pos = np.searchsorted(sorted_keys, query, side="left")
    pos_clipped = np.clip(pos, 0, max(len(sorted_keys) - 1, 0))
    ok = (pos < len(sorted_keys)) & (sorted_keys[pos_clipped] == query)
    rows_j = np.full(rows_i.shape, -1, dtype=np.int64)
    rows_j[ok] = order[pos_clipped[ok]]
    keep = rows_j >= 0
    i = rows_i[keep]
    j = rows_j[keep]
    first = i < j
    i, j = i[first], j[first]
    return {"i": i.astype(np.int64), "j": j.astype(np.int64),
            "n_paired_rows": int(keep.sum()),
            "n_events_with_pair": int(len(np.unique(event[rows_i])))}


def subset(values: dict, mask: np.ndarray) -> dict:
    return {k: np.asarray(v)[mask] for k, v in values.items()}


def stage_sample(args) -> None:
    VERIFY.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    rows = load_val_rows(args.dataset)
    event = event_keys(rows)                      # ordinal event id, for bootstrap grouping
    event_true = rows["event"].astype(np.int64)   # CMS event number, for the event%20 halves
    pass_b = rows["pass_dxy"] == 1
    log("val pass_dxy==1: %d / %d" % (int(pass_b.sum()), len(pass_b)))

    truth_res_full = M.residuals(rows["gen_pt"], rows["gen_eta"], rows["gen_phi"],
                                 rows["reco_pt"], rows["reco_eta"], rows["reco_phi"])
    keep = pass_b
    truth_res = subset(truth_res_full, keep)
    t0 = time.time()
    model = load_b0(args.params)
    out = sample_model(model, {k: rows[k][keep] for k in
                               ("gen_pt", "gen_eta", "gen_phi", "gen_charge")}, args.seed)
    model_res_full = M.residuals(rows["gen_pt"][keep], rows["gen_eta"][keep], rows["gen_phi"][keep],
                                 out["pt_reco"].astype(np.float64), out["eta_reco"].astype(np.float64),
                                 out["phi_reco"].astype(np.float64))
    gen_pt = rows["gen_pt"][keep]
    gen_eta = rows["gen_eta"][keep]
    gen_phi = rows["gen_phi"][keep]
    gen_q = rows["gen_charge"][keep].astype(np.int64)
    cells_d4 = cells_of(gen_pt, gen_eta, gen_q, GRID_D4)
    cells_fine = cells_of(gen_pt, gen_eta, gen_q, GRID_FINE)
    ev_keep = event[keep]
    ev_true_keep = event_true[keep]

    pairs_full = build_pairs(rows, event)
    compact = np.cumsum(pass_b.astype(np.int64)) - 1
    pi, pj = pairs_full["i"], pairs_full["j"]
    pair_ok = pass_b[pi] & pass_b[pj]
    pair_i = compact[pi[pair_ok]]
    pair_j = compact[pj[pair_ok]]
    log("pairs (both pass_dxy==1): %d" % len(pair_i))

    np.savez_compressed(
        CACHE / ("sample_%s.npz" % args.tag),
        truth_r_k=truth_res["r_k"], truth_d_eta=truth_res["d_eta"], truth_d_phi=truth_res["d_phi"],
        model_r_k=model_res_full["r_k"], model_d_eta=model_res_full["d_eta"],
        model_d_phi=model_res_full["d_phi"],
        pt_reco=out["pt_reco"], eta_reco=out["eta_reco"], phi_reco=out["phi_reco"],
        flags=out["flags"], q_reco=out["q_reco"],
        gen_pt=gen_pt, gen_eta=gen_eta, gen_phi=gen_phi, gen_q=gen_q,
        cells_d4=cells_d4, cells_fine=cells_fine, event=ev_true_keep, event_key=ev_keep,
        pair_i=pair_i, pair_j=pair_j,
        val_event=event_true, val_event_key=event, val_pass_dxy=rows["pass_dxy"].astype(np.uint8),
    )
    meta = {
        "dataset": args.dataset,
        "params_path": str(Path(args.params)),
        "params_sha256": sha256_of(args.params),
        "seed": int(args.seed),
        "n_val_rows": int(len(event)),
        "n_val_cut_b": int(keep.sum()),
        "n_pairs_cut_b": int(len(pair_i)),
        "n_events_with_pair": int(pairs_full["n_events_with_pair"]),
        "sample_seconds": round(time.time() - t0, 2),
        "n_flags_bit3": int((np.asarray(out["flags"]) & 8).astype(bool).sum()),
        "n_rk_le_minus1": int((model_res_full["r_k"] <= -1).sum()),
    }
    meta["model_output_flags_first"] = int(np.asarray(out["flags"])[0]) if len(out["flags"]) else None
    write_json(CACHE / ("sample_%s_meta.json" % args.tag), meta)
    log("sample stage done: %s" % json.dumps(meta["sample_seconds"]))


def zero_ref_d4(sample: dict, n_boot: int, mmd_points: int) -> dict:
    truth = {"r_k": sample["truth_r_k"], "d_eta": sample["truth_d_eta"], "d_phi": sample["truth_d_phi"]}
    cells = sample["cells_d4"]
    ev = np.asarray(sample["event"], dtype=np.int64)          # CMS event number
    ekey = np.asarray(sample.get("event_key", sample["event"]), dtype=np.int64)
    mask_a = (ev % 20) == 1
    mask_b = (ev % 20) == 11
    log("zero-ref halves: A=%d rows, B=%d rows (event%%20==1 vs ==11)" % (int(mask_a.sum()), int(mask_b.sum())))
    t0 = time.time()
    ref = M.zero_reference(
        subset(truth, mask_a), subset(truth, mask_b),
        cells[mask_a], cells[mask_b], GRID_D4,
        n_boot=n_boot, seed=SEED,
        event_key_a=ekey[mask_a], event_key_b=ekey[mask_b],
        mmd_max_points=mmd_points,
    )
    ref["seconds"] = round(time.time() - t0, 1)
    ref["split_rule"] = ("val rows are event%10==1, so the task-book event%2 split is degenerate; "
                         "halves are event%20==1 and event%20==11 (both inside val)")
    log("zero reference done in %.1f s" % ref["seconds"])
    return ref


def robust_mmd(sample: dict, mmd_points: int) -> dict:
    """Single-shot MMD^2 per D4 cell with a larger cap (robustness check)."""
    truth = np.stack([sample["truth_r_k"], sample["truth_d_eta"], sample["truth_d_phi"]], axis=1)
    model = np.stack([sample["model_r_k"], sample["model_d_eta"], sample["model_d_phi"]], axis=1)
    cells = sample["cells_d4"]
    out = []
    t0 = time.time()
    for cell in range(int(GRID_D4.n_cells)):
        mt = cells == cell
        r = M.mmd2(model[mt], truth[mt], seed=SEED, max_points=mmd_points)
        r["cell"] = int(cell)
        out.append(r)
    log("robust MMD^2 (n<=%d) done in %.1f s" % (mmd_points, time.time() - t0))
    return {"mmd_max_points": int(mmd_points), "per_cell": out, "seconds": round(time.time() - t0, 1)}


def pair_block(sample: dict, n_boot: int, mmd_points: int) -> dict:
    pi = np.asarray(sample["pair_i"], dtype=np.int64)
    pj = np.asarray(sample["pair_j"], dtype=np.int64)
    if len(pi) == 0:
        return {"n_pairs": 0, "note": "no pair with both muons in val and cut B"}
    t_rk = np.asarray(sample["truth_r_k"], dtype=np.float64)
    m_rk = np.asarray(sample["model_r_k"], dtype=np.float64)
    t_cloud = np.stack([t_rk[pi], t_rk[pj]], axis=1)
    m_cloud = np.stack([m_rk[pi], m_rk[pj]], axis=1)
    t0 = time.time()
    p_truth = M.pair_metrics(t_rk, pi, pj, seed=SEED, mmd_max_points=mmd_points)
    p_model = M.pair_metrics(m_rk, pi, pj, seed=SEED, mmd_max_points=mmd_points,
                             reference_r_k=t_rk)
    rng = np.random.default_rng(SEED)
    boots = {"pearson": [], "mmd2": []}
    n = len(pi)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        c = t_cloud[idx]
        boots["pearson"].append(float(np.corrcoef(c[:, 0], c[:, 1])[0, 1]))
        boots["mmd2"].append(float(M.mmd2(c, t_cloud, seed=SEED, max_points=mmd_points)["mmd2"]))
    ev = np.asarray(sample["event"], dtype=np.int64)
    pa = (ev[pi] % 20) == 1
    pb = (ev[pi] % 20) == 11
    halves = {"n_a": int(pa.sum()), "n_b": int(pb.sum())}
    if pa.sum() > 2 and pb.sum() > 2:
        halves["pearson_a"] = float(np.corrcoef(t_cloud[pa, 0], t_cloud[pa, 1])[0, 1])
        halves["pearson_b"] = float(np.corrcoef(t_cloud[pb, 0], t_cloud[pb, 1])[0, 1])
        halves["mmd2_a_vs_b"] = float(M.mmd2(t_cloud[pa], t_cloud[pb], seed=SEED,
                                            max_points=mmd_points)["mmd2"])
    res = {
        "n_pairs": int(n),
        "truth": p_truth,
        "model": p_model,
        "bootstrap": {
            "n_boot": int(n_boot),
            "seed": SEED,
            "pearson": {"mean": float(np.mean(boots["pearson"])), "std": float(np.std(boots["pearson"]))},
            "mmd2": {"mean": float(np.mean(boots["mmd2"])), "std": float(np.std(boots["mmd2"]))},
        },
        "halves": halves,
        "seconds": round(time.time() - t0, 1),
    }
    return res


def stage_metrics(args) -> dict:
    sample = dict(np.load(CACHE / ("sample_%s.npz" % args.tag)))
    meta = json.load(open(CACHE / ("sample_%s_meta.json" % args.tag), encoding="utf-8"))
    truth = {"r_k": sample["truth_r_k"], "d_eta": sample["truth_d_eta"], "d_phi": sample["truth_d_phi"]}
    model = {"r_k": sample["model_r_k"], "d_eta": sample["model_d_eta"], "d_phi": sample["model_d_phi"]}
    cells = sample["cells_d4"]
    truth_cells = cells
    model_cells = cells

    t0 = time.time()
    cmp = M.compare_cells(model, truth, model_cells, truth_cells, GRID_D4,
                          seed=SEED, mmd_max_points=MMD_POINTS)
    compare_seconds = time.time() - t0
    log("compare_cells done in %.1f s" % compare_seconds)

    ref = zero_ref_d4(sample, args.n_boot, MMD_POINTS)
    if not args.skip_robust:
        robust = robust_mmd(sample, MMD_POINTS_ROBUST)
    else:
        robust = None

    t0 = time.time()
    prof_truth = M.profiles(truth["r_k"], sample["cells_fine"], GRID_FINE, phi=sample["gen_phi"],
                            eta_edges=GRID_D4.eta_edges, n_phi_bins=N_PHI_BINS)
    prof_model = M.profiles(model["r_k"], sample["cells_fine"], GRID_FINE, phi=sample["gen_phi"],
                            eta_edges=GRID_D4.eta_edges, n_phi_bins=N_PHI_BINS)
    prof_time = time.time() - t0
    log("profiles done in %.1f s" % prof_time)

    fine_truth = M.cell_stats(truth["r_k"], sample["cells_fine"], GRID_FINE)
    fine_model = M.cell_stats(model["r_k"], sample["cells_fine"], GRID_FINE)
    pairs = pair_block(sample, args.n_boot, MMD_POINTS)

    zero_cells = {}
    for entry in ref.get("bootstrap", {}).get("per_cell", []):
        zero_cells[int(entry["cell"])] = entry
    rk_20000 = {}
    if robust is not None:
        rk_20000 = {int(e["cell"]): e for e in robust["per_cell"]}

    table = []
    for entry in cmp["cells"]:
        cell = int(entry["cell"])
        z = zero_cells.get(cell, {})
        row = dict(entry)
        row["mmd2_20000"] = rk_20000.get(cell, {}).get("mmd2")
        row["mmd2_20000_n_a"] = rk_20000.get(cell, {}).get("n_a")
        for key in ("offset", "width", "d_f3", "d_f5", "mmd2", "ks_mean"):
            if key in z and isinstance(z[key], dict):
                for stat in ("mean", "std"):
                    if stat in z[key]:
                        row["zero_%s_%s" % (key, stat)] = z[key][stat]
        for key in ("offset", "width", "d_f3", "d_f5", "mmd2"):
            if key in row and isinstance(row[key], (int, float)):
                mean = row.get("zero_%s_mean" % key)
                std = row.get("zero_%s_std" % key)
                row["z_%s" % key] = ((row[key] - mean) / std) if (std and mean is not None and std > 0) else None
                row["ratio_%s" % key] = (row[key] / mean) if (mean not in (None, 0.0)) else None
        table.append(row)

    payload = {
        "task": "H4",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": git_commit(),
        "dataset": meta["dataset"],
        "dataset_manifest_sha256": sha256_of(paths.manifest_path(meta["dataset"])),
        "split": "val",
        "cut": {"name": "pass_dxy_eq_1", "definition": "|dxy| < 0.05 cm"},
        "n_val_rows": meta["n_val_rows"],
        "n_val_cut_b": meta["n_val_cut_b"],
        "model": {"model_id": "b0_gauss", "params_path": meta["params_path"],
                  "params_sha256": meta["params_sha256"], "sampling_seed": meta["seed"],
                  "n_flags_bit3": meta["n_flags_bit3"], "n_rk_le_minus1": meta["n_rk_le_minus1"]},
        "seeds": {"sampling": meta["seed"], "metrics": SEED, "bootstrap": SEED, "mmd": SEED},
        "grid_d4": {"eta_edges": list(GRID_D4.eta_edges), "pt_edges": list(GRID_D4.pt_edges),
                    "n_cells": int(GRID_D4.n_cells), "outside_index": int(GRID_D4.outside_index)},
        "sample_stats": {"truth": M.sample_stats(truth["r_k"]), "model": M.sample_stats(model["r_k"])},
        "d4": {"compare_cells": cmp,
               "mmd_max_points": MMD_POINTS,
               "robust_mmd": robust},
        "zero_reference": ref,
        "fine_grid": {"cell_stats_truth": fine_truth, "cell_stats_model": fine_model,
                      "profiles_truth": prof_truth, "profiles_model": prof_model},
        "pairs": pairs,
        "cell_table": table,
        "runtime_seconds": {"compare_cells": round(compare_seconds, 1),
                           "profiles": round(prof_time, 1), "pairs": pairs.get("seconds")},
        "notes": [
            "offset/width/d_f3/d_f5/ks/mmd2 per cell come from metrics.compare_cells (model vs truth).",
            "zero_* fields are the event-level bootstrap distribution of the same metric for a perfect model",
            "  (truth resampled by event with replacement, 50 draws, same n and same mmd_max_points).",
            "ratio_* is model_value / zero_mean (reported literally; when zero_mean is 0 or None the ratio is null).",
            "z_* = (model_value - zero_mean) / zero_std.",
            "mmd2_20000 is a single-shot MMD^2 with a larger point cap (robustness check, different n from mmd2).",
        ],
    }
    write_json(VERIFY / "H4_b0_val_metrics.json", payload)
    write_csv(VERIFY / "H4_cell_summary_40.csv", table)
    return payload


CSV_COLUMNS = [
    "cell", "label", "eta_bin", "pt_bin", "q", "N_truth", "N_model",
    "truth_med", "truth_sigma68", "model_med", "model_sigma68",
    "offset", "width", "d_f3", "d_f5",
    "ks_r_k", "ks_d_eta", "ks_d_phi", "mmd2", "mmd2_20000",
    "zero_offset_mean", "zero_offset_std", "z_offset", "ratio_offset",
    "zero_width_mean", "zero_width_std", "z_width", "ratio_width",
    "zero_d_f3_mean", "zero_d_f3_std", "z_d_f3", "ratio_d_f3",
    "zero_d_f5_mean", "zero_d_f5_std", "z_d_f5", "ratio_d_f5",
    "zero_mmd2_mean", "zero_mmd2_std", "z_mmd2", "ratio_mmd2",
]


def write_csv(path: Path, table: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for row in table:
            flat = dict(row)
            flat["truth_med"] = (row.get("truth") or {}).get("med")
            flat["truth_sigma68"] = (row.get("truth") or {}).get("sigma68")
            flat["model_med"] = (row.get("model") or {}).get("med")
            flat["model_sigma68"] = (row.get("model") or {}).get("sigma68")
            ks = row.get("ks") or {}
            flat["ks_r_k"] = (ks.get("r_k") or {}).get("statistic")
            flat["ks_d_eta"] = (ks.get("d_eta") or {}).get("statistic")
            flat["ks_d_phi"] = (ks.get("d_phi") or {}).get("statistic")
            w.writerow(flat)
    log("wrote %s" % path.relative_to(ROOT))


def stage_figures(args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    payload = json.load(open(VERIFY / "H4_b0_val_metrics.json", encoding="utf-8"))
    sample = dict(np.load(CACHE / ("sample_%s.npz" % args.tag)))
    q = np.asarray(sample["gen_q"])
    phi = np.asarray(sample["gen_phi"])
    eta = np.asarray(sample["gen_eta"])
    plot_phi(sample, payload, q, phi, eta, plt)
    plot_tails(sample, q, plt)


def plot_phi(sample, payload, q, phi, eta, plt) -> None:
    edges = np.array(payload["grid_d4"]["eta_edges"], dtype=float)
    centers = np.linspace(-np.pi, np.pi, 13)
    widths = np.diff(centers)
    prof_t = payload["fine_grid"]["profiles_truth"]["phi"]
    prof_m = payload["fine_grid"]["profiles_model"]["phi"]
    fig, axes = plt.subplots(2, len(edges) - 1, figsize=(3.6 * (len(edges) - 1), 7.0),
                             sharex=True)
    for j in range(len(edges) - 1):
        for i, key in enumerate(("med", "sigma68")):
            ax = axes[i][j]
            for prof, ls, lw, src in ((prof_t, "-", 1.6, "truth"), (prof_m, "--", 1.4, "B0")):
                for qq, c in ((1, "C0"), (-1, "C3")):
                    xs, ys = [], []
                    for entry in prof:
                        if int(entry["eta_bin"]) != j or int(entry["q"]) != qq:
                            continue
                        val = entry.get(key)
                        if val is None:
                            continue
                        xs.append(0.5 * (entry["range"][0] + entry["range"][1]))
                        ys.append(val)
                    if xs:
                        ax.plot(xs, ys, ls, color=c, lw=lw,
                                label="%s q=%+d" % (src, qq))
            ax.set_title("|eta| bin %d  (rows: med above, sigma68 below)" % j, fontsize=8.5)
            if i == 0:
                ax.set_ylabel("med r_k", fontsize=9)
            else:
                ax.set_ylabel("sigma68 r_k", fontsize=9)
            if i == 1:
                ax.set_xlabel("gen phi", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(alpha=0.25, lw=0.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.suptitle("B0 vs truth: r_k vs gen phi by |eta| bin and charge (val, cut B; B0 curves are flat in phi by construction)",
                 fontsize=9.5, y=0.985)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "fig_H4_phi_profiles.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    log("wrote %s" % out.relative_to(ROOT))


def plot_tails(sample, q, plt) -> None:
    cells = np.asarray(sample["cells_d4"])
    t = np.asarray(sample["truth_r_k"], dtype=np.float64)
    m = np.asarray(sample["model_r_k"], dtype=np.float64)
    edges = np.linspace(-0.2, 0.2, 81)
    fig, axes = plt.subplots(5, 8, figsize=(16, 9), sharex=True)
    for cell in range(40):
        ax = axes[cell // 8][cell % 8]
        mt = cells == cell
        ax.hist(t[mt], bins=edges, histtype="step", color="C0", lw=1.0, density=True, label="truth")
        ax.hist(m[mt], bins=edges, histtype="step", color="C1", lw=1.0, density=True, label="B0")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 3e2)
        ax.set_title("cell %d (N=%d)" % (cell, int(mt.sum())), fontsize=7)
        ax.tick_params(labelsize=6)
    axes[0][0].legend(fontsize=6, frameon=False)
    fig.suptitle("r_k tails by D4 cell: B0 vs truth (val, cut B, log y)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "fig_H4_tails.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    log("wrote %s" % out.relative_to(ROOT))


def parse_args(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "sample", "metrics", "figures"), default="all")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--params", default=str(PARAMS))
    ap.add_argument("--tag", default="b0_val")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--skip-robust", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    VERIFY.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "sample"):
        stage_sample(args)
    if args.stage in ("all", "metrics"):
        stage_metrics(args)
    if args.stage in ("all", "figures"):
        stage_figures(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
