"""T6 H2 probe: build the cached D4 residual tables, self-check against the
golden values, time the zero-reference pipeline, and write verify/T6 JSONs.

Stages (all read-only w.r.t. work/datasets and D:\\cms_opendata):
  cache    build code/t6_metrics_cache/ from the 8 train/val shards
  golden   recompute golden r_k samples (all, 20 D4 cells, outside)
  timing   measure compare_cells + bootstrap components on val halves
  full     run the full 50-boot zero reference (slow) and 20k-point MMD check
  pairs    two-muon pair metrics on val halves
  assemble merge intermediate JSONs into verify/T6/H2_metrics_spec.json

Only split==0 (train) and split==1 (val) rows are read; test rows are dropped
without any statistic.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

from otus_fastsim import metrics as M  # noqa: E402

DATA = Path(r"D:\otus_program_data\otus_fastsim\datasets") / "sim12353_muons_v1"
CACHE = Path(r"D:\otus_program_data\otus_fastsim\t6_metrics_cache")
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6"
GOLDEN = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\tests\otus_fastsim") / "golden" / "golden_values.json"
SEED = 20261106
MMD_CAP = 5000
MMD_ROBUST = 20000

TRAIN_COLS = [
    "split", "pass_dxy", "gen_pt", "gen_eta", "gen_phi", "gen_charge",
    "reco_pt", "reco_eta", "reco_phi",
]
VAL_COLS = TRAIN_COLS + ["event", "event_index", "muon_index", "other_muon_index"]


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", path, "({} bytes)".format(path.stat().st_size))


def rel_diff(calc: float, ref: float) -> float:
    return abs(float(calc) - float(ref)) / max(abs(float(ref)), 1e-12)


def build_cache() -> dict:
    CACHE.mkdir(parents=True, exist_ok=True)
    parts = sorted(DATA.glob("part-*.npz"))
    if not parts:
        raise SystemExit("no input shards found in {}".format(DATA))

    train_rk: list[np.ndarray] = []
    train_base: list[np.ndarray] = []
    val = {key: [] for key in (
        "rk", "deta", "dphi", "phi", "event", "event_index", "muon", "other",
        "cells", "gen_pt", "gen_eta", "gen_charge",
    )}
    counts = {"rows": 0, "train_pass": 0, "val_pass": 0, "test_rows": 0}

    t0 = time.perf_counter()
    for part in parts:
        with np.load(part) as zf:
            arrays = {key: zf[key] for key in VAL_COLS}
        split = arrays["split"]
        pass_dxy = arrays["pass_dxy"]
        counts["rows"] += int(split.size)
        counts["train_pass"] += int(np.count_nonzero((split == 0) & (pass_dxy == 1)))
        counts["val_pass"] += int(np.count_nonzero((split == 1) & (pass_dxy == 1)))
        counts["test_rows"] += int(np.count_nonzero(split == 2))

        m_tr = (split == 0) & (pass_dxy == 1)
        m_va = (split == 1) & (pass_dxy == 1)

        def res_for(mask):
            return M.residuals(
                arrays["gen_pt"][mask], arrays["gen_eta"][mask], arrays["gen_phi"][mask],
                arrays["reco_pt"][mask], arrays["reco_eta"][mask], arrays["reco_phi"][mask],
            )

        res_tr = res_for(m_tr)
        cells_tr = M.cell_index(
            arrays["gen_pt"][m_tr], arrays["gen_eta"][m_tr],
            arrays["gen_charge"][m_tr], M.GRID_D4,
        )
        train_rk.append(res_tr["r_k"])
        train_base.append((cells_tr // 2).astype(np.int16))

        res_va = res_for(m_va)
        val["rk"].append(res_va["r_k"])
        val["deta"].append(res_va["d_eta"])
        val["dphi"].append(res_va["d_phi"])
        val["phi"].append(arrays["gen_phi"][m_va])
        val["event"].append(arrays["event"][m_va])
        val["event_index"].append(arrays["event_index"][m_va])
        val["muon"].append(arrays["muon_index"][m_va])
        val["other"].append(arrays["other_muon_index"][m_va])
        val["cells"].append(
            M.cell_index(
                arrays["gen_pt"][m_va], arrays["gen_eta"][m_va],
                arrays["gen_charge"][m_va], M.GRID_D4,
            ).astype(np.int16)
        )
        val["gen_pt"].append(arrays["gen_pt"][m_va])
        val["gen_eta"].append(arrays["gen_eta"][m_va])
        val["gen_charge"].append(arrays["gen_charge"][m_va])
        del arrays
        print("cached", part.name, counts)

    t_build = time.perf_counter() - t0

    rk_tr = np.concatenate(train_rk)
    base_tr = np.concatenate(train_base)
    np.save(CACHE / "train_rk.npy", rk_tr)
    np.save(CACHE / "train_base.npy", base_tr)
    np.savez(CACHE / "val.npz", **{key: np.concatenate(vals) for key, vals in val.items()})
    meta = {
        "parts": [p.name for p in parts],
        "counts": counts,
        "train_rk_n": int(rk_tr.size),
        "val_rk_n": int(val["rk"][0].size if len(val["rk"]) == 1 else sum(v.size for v in val["rk"])),
        "build_seconds": round(t_build, 3),
        "cache_dir": str(CACHE.relative_to(ROOT)),
    }
    write_json(CACHE / "meta.json", meta)
    return meta


def load_cache() -> dict:
    meta = json.loads((CACHE / "meta.json").read_text(encoding="utf-8"))
    rk_tr = np.load(CACHE / "train_rk.npy")
    base_tr = np.load(CACHE / "train_base.npy")
    with np.load(CACHE / "val.npz") as zf:
        val = {key: zf[key] for key in zf.files}
    return {"meta": meta, "train_rk": rk_tr, "train_base": base_tr, "val": val}


def split_val(val: dict) -> dict:
    event = np.asarray(val["event"], dtype=np.int64)
    a = (event % 20) < 10
    b = ~a
    out = {
        "event": event,
        "n_a": int(np.count_nonzero(a)),
        "n_b": int(np.count_nonzero(b)),
        "n_val_event_mod2_even": int(np.count_nonzero(event % 2 == 0)),
        "n_val": int(event.size),
    }
    for side, mask in (("a", a), ("b", b)):
        out[side] = {
            "r_k": np.asarray(val["rk"])[mask],
            "d_eta": np.asarray(val["deta"])[mask],
            "d_phi": np.asarray(val["dphi"])[mask],
            "phi": np.asarray(val["phi"])[mask],
            "event": event[mask],
            "event_index": np.asarray(val["event_index"], dtype=np.int64)[mask],
            "muon": np.asarray(val["muon"], dtype=np.int64)[mask],
            "other": np.asarray(val["other"], dtype=np.int64)[mask],
            "cells": np.asarray(val["cells"], dtype=np.int64)[mask],
            "gen_pt": np.asarray(val["gen_pt"])[mask],
            "gen_eta": np.asarray(val["gen_eta"])[mask],
            "gen_charge": np.asarray(val["gen_charge"])[mask],
        }
    return out


def res_of(side: dict) -> dict:
    return {"r_k": side["r_k"], "d_eta": side["d_eta"], "d_phi": side["d_phi"]}


def golden_check() -> dict:
    cache = load_cache()
    rk = cache["train_rk"]
    base = cache["train_base"].astype(np.int64)
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))["r_k"]["samples"]["pass_dxy_eq_1"]

    # Map every train row to a D4 cell with charge +1 so base cell b -> cell 2b,
    # which reproduces the charge-merged golden D4 cells exactly.
    cells = np.where(base < 20, base * 2, M.GRID_D4.outside_index).astype(np.int64)
    t0 = time.perf_counter()
    stats = M.cell_stats(rk, cells, M.GRID_D4)
    dt = time.perf_counter() - t0
    all_stats = M.sample_stats(rk)

    def compare_stats(calc, ref):
        out = {}
        max_rel = 0.0
        for key in ("med", "sigma68", "sigma_IQR", "f3", "f5"):
            d = rel_diff(calc[key], ref[key])
            out[key] = {"calc": calc[key], "golden": ref[key], "rel_diff": d}
            max_rel = max(max_rel, d)
        out["N"] = {"calc": int(calc["N"]), "golden": int(ref["N"]), "equal": int(calc["N"]) == int(ref["N"])}
        out["max_rel_diff"] = max_rel
        out["pass"] = out["N"]["equal"] and max_rel <= 1e-6
        return out

    entry_by_cell = {int(e["cell"]): e for e in stats["cells"]}
    cells_out = []
    worst = 0.0
    for ref_cell in golden["cells"]:
        b = int(ref_cell["cell"])
        entry = entry_by_cell.get(2 * b)
        if entry is None:
            raise SystemExit("missing cell {} in cell_stats".format(2 * b))
        cmp = compare_stats(entry, ref_cell)
        worst = max(worst, cmp["max_rel_diff"])
        cells_out.append({"golden_cell": b, "two_charge_cell": 2 * b, **cmp})

    outside = compare_stats(stats["outside"], golden["outside_grid"])
    all_cmp = compare_stats(all_stats, golden["all"])
    n_cells_sum = sum(int(e["N"]) for e in stats["cells"])
    n_outside = int(stats["outside"]["N"])
    n_used = int(stats["n_used"])
    n_total = n_used + n_outside
    n_ok = n_total == int(golden["n_used"])
    result = {
        "dataset": "sim12353_muons_v1",
        "sample": "r_k.samples.pass_dxy_eq_1",
        "n_used": n_used,
        "n_used_note": "cell_stats.n_used counts rows inside the grid only; the outside bucket is reported separately",
        "n_nonfinite_dropped": int(stats["n_nonfinite_dropped"]),
        "n_cells_sum": n_cells_sum,
        "n_outside": n_outside,
        "n_total": n_total,
        "n_sum_check": n_cells_sum == n_used and n_total == int(golden["n_used"]),
        "all": all_cmp,
        "outside": outside,
        "cells": cells_out,
        "worst_cell_rel_diff": worst,
        "golden": {
            "n_used": int(golden["n_used"]),
            "n_nonfinite_dropped": int(golden["n_nonfinite_dropped"]),
            "n_total": int(golden["n_used"]),
        },
        "tolerance_rel": 1e-6,
        "pass": bool(all_cmp["pass"] and outside["pass"] and worst <= 1e-6 and n_ok),
        "cell_stats_seconds": round(dt, 3),
        "source": str(GOLDEN.relative_to(ROOT)),
    }
    write_json(VERIFY / "H2_golden_check.json", result)
    return result


def cell_cloud(side: dict, cell: int) -> np.ndarray:
    mask = side["cells"] == cell
    finite = mask & np.isfinite(side["r_k"]) & np.isfinite(side["d_eta"]) & np.isfinite(side["d_phi"])
    return np.column_stack([side["r_k"][finite], side["d_eta"][finite], side["d_phi"][finite]])


def build_pairs(side: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pair rows inside one val half via event_index*32 + muon_index."""
    ei = side["event_index"].astype(np.int64)
    mu = side["muon"].astype(np.int64)
    other = side["other"].astype(np.int64)
    key = ei * 32 + mu
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    target = ei * 32 + other
    pos = np.searchsorted(sorted_key, target)
    pos = np.clip(pos, 0, max(sorted_key.size - 1, 0))
    valid = (other >= 0) & (sorted_key[pos] == target)
    j = order[pos]
    i = np.arange(ei.size)
    keep = valid & (i < j)
    return i[keep], j[keep]


def timing_stage() -> dict:
    cache = load_cache()
    split = split_val(cache["val"])
    a, b = split["a"], split["b"]
    grid = M.GRID_D4
    out: dict = {
        "n_val": split["n_val"],
        "n_a": split["n_a"],
        "n_b": split["n_b"],
        "n_val_event_mod2_even": split["n_val_event_mod2_even"],
        "split_rule": "(event % 20) < 10 vs >= 10 within event % 10 == 1",
        "seed": SEED,
        "mmd_max_points": MMD_CAP,
    }

    t0 = time.perf_counter()
    comp_ab = M.compare_cells(res_of(a), res_of(b), a["cells"], b["cells"], grid,
                              seed=SEED, mmd_max_points=MMD_CAP)
    t_ab = time.perf_counter() - t0
    t0 = time.perf_counter()
    comp_ba = M.compare_cells(res_of(b), res_of(a), b["cells"], a["cells"], grid,
                              seed=SEED, mmd_max_points=MMD_CAP)
    t_ba = time.perf_counter() - t0
    out["halves"] = {
        "a_to_b_seconds": round(t_ab, 3),
        "b_to_a_seconds": round(t_ba, 3),
        "total_seconds": round(t_ab + t_ba, 3),
        "a_to_b_summary": comp_ab["summary"],
        "a_to_b_n_cells": len(comp_ab["cells"]),
        "b_to_a_n_cells": len(comp_ba["cells"]),
    }

    t0 = time.perf_counter()
    boot1 = M._bootstrap_distribution(res_of(a), a["cells"], res_of(b), b["cells"], grid,
                                      n_boot=1, seed=SEED, event_key=b["event_index"],
                                      mmd_max_points=MMD_CAP)
    t_b1 = time.perf_counter() - t0
    t0 = time.perf_counter()
    M._bootstrap_distribution(res_of(a), a["cells"], res_of(b), b["cells"], grid,
                              n_boot=3, seed=SEED, event_key=b["event_index"],
                              mmd_max_points=MMD_CAP)
    t_b3 = time.perf_counter() - t0
    slope = (t_b3 - t_b1) / 2.0
    prep = t_b1 - slope
    projected = t_ab + t_ba + prep + 50.0 * slope
    out["bootstrap_components"] = {
        "n_boot_1_seconds": round(t_b1, 3),
        "n_boot_3_seconds": round(t_b3, 3),
        "per_boot_seconds": round(slope, 3),
        "fixed_prep_seconds": round(prep, 3),
        "projected_n_boot_50_seconds": round(projected, 3),
        "projected_n_boot_50_minutes": round(projected / 60.0, 2),
        "n_cells_boot": len(boot1["per_cell"]),
        "per_metric_keys": sorted(boot1["per_metric"].keys()),
        "resampling_unit": boot1["resampling_unit"],
        "mmd_n_used_first_cell": boot1["per_cell"][0]["mmd2"]["mean"] if boot1["per_cell"] else None,
    }

    # Single-cell MMD timings at 5000 and 20000 points for the largest cell.
    entries = [e for e in comp_ab["cells"] if e["N_truth"] > 0]
    largest = max(entries, key=lambda e: e["N_truth"])
    cell = int(largest["cell"])
    cloud_a = cell_cloud(a, cell)
    cloud_b = cell_cloud(b, cell)
    out["largest_cell"] = {
        "cell": cell,
        "label": grid.cell_label(cell),
        "n_truth_a": int(cloud_a.shape[0]),
        "n_truth_b": int(cloud_b.shape[0]),
    }
    for cap in (MMD_CAP, MMD_ROBUST):
        t0 = time.perf_counter()
        mmd = M.mmd2(cloud_a, cloud_b, seed=SEED, max_points=cap)
        dt = time.perf_counter() - t0
        out["largest_cell"]["mmd_{}".format(cap)] = {
            "seconds": round(dt, 3),
            "mmd2": mmd["mmd2"],
            "bandwidth": mmd["bandwidth"],
            "bandwidth_n": mmd.get("bandwidth_n"),
            "n_a": mmd["n_a"],
            "n_b": mmd["n_b"],
        }

    # Profile timing/structure on the fine grid (values = r_k of val half a).
    fine_cells = M.cell_index(a["gen_pt"], a["gen_eta"], a["gen_charge"], M.GRID_FINE)
    t0 = time.perf_counter()
    prof = M.profiles(a["r_k"], fine_cells, M.GRID_FINE, phi=a["phi"],
                      eta_edges=M.GRID_D4.eta_edges, n_phi_bins=12)
    dt = time.perf_counter() - t0
    out["profiles_fine"] = {
        "seconds": round(dt, 3),
        "n_pt": len(prof["pt"]),
        "n_eta": len(prof["eta"]),
        "n_phi": len(prof["phi"]),
        "n_pt_bins_nonempty": sum(1 for e in prof["pt"] if e["N"] > 0),
        "n_eta_bins_nonempty": sum(1 for e in prof["eta"] if e["N"] > 0),
        "n_phi_bins_nonempty": sum(1 for e in prof["phi"] if e["N"] > 0),
        "phi_bin0": prof["phi"][0],
        "eta_edges_used": list(M.GRID_D4.eta_edges),
    }

    # Pair metrics on both halves.
    pair_out = {}
    for name, side in (("a", a), ("b", b)):
        t0 = time.perf_counter()
        i, j = build_pairs(side)
        t_pairs = time.perf_counter() - t0
        pm_self = M.pair_metrics(side["r_k"], i, j, seed=SEED, mmd_max_points=MMD_CAP,
                                 reference_r_k=side["r_k"])
        shifted = side["r_k"] + 0.01
        pm_shift = M.pair_metrics(shifted, i, j, seed=SEED, mmd_max_points=MMD_CAP,
                                  reference_r_k=side["r_k"])
        pair_out[name] = {
            "build_pairs_seconds": round(t_pairs, 3),
            "n_pairs": pm_self["n_pairs"],
            "n_used": pm_self["n_used"],
            "pearson": pm_self["pearson"],
            "self_mmd2": None if pm_self["mmd2"] is None else pm_self["mmd2"]["mmd2"],
            "shifted_mmd2": None if pm_shift["mmd2"] is None else pm_shift["mmd2"]["mmd2"],
            "mmd_dim": None if pm_self["mmd2"] is None else pm_self["mmd2"].get("dim"),
        }
    out["pairs"] = pair_out
    out["seconds_total"] = round(t_ab + t_ba + t_b1 + t_b3, 3)
    write_json(VERIFY / "H2_timing.json", out)
    return out


def full_stage() -> list[str]:
    cache = load_cache()
    split = split_val(cache["val"])
    a, b = split["a"], split["b"]
    grid = M.GRID_D4
    written = []

    t0 = time.perf_counter()
    zr = M.zero_reference(res_of(a), res_of(b), a["cells"], b["cells"], grid,
                          n_boot=50, seed=SEED, event_key_a=a["event_index"],
                          event_key_b=b["event_index"], mmd_max_points=MMD_CAP)
    dt = time.perf_counter() - t0
    compact = {
        "n_boot": 50,
        "seed": SEED,
        "mmd_max_points": MMD_CAP,
        "seconds": round(dt, 3),
        "n_rows_a": int(a["r_k"].size),
        "n_rows_b": int(b["r_k"].size),
        "n_events_a": int(np.unique(a["event_index"]).size),
        "n_events_b": int(np.unique(b["event_index"]).size),
        "split_rule": zr["split_rule"],
        "halves": {
            side: {
                "summary": zr["halves"][side]["summary"],
                "n_cells": len(zr["halves"][side]["cells"]),
            }
            for side in ("a_to_b", "b_to_a")
        },
        "bootstrap": {
            "resampling_unit": zr["bootstrap"]["resampling_unit"],
            "per_metric": {
                key: {"mean": val["mean"], "std": val["std"]}
                for key, val in zr["bootstrap"]["per_metric"].items()
            },
            "per_cell": [
                {
                    "cell": e["cell"],
                    "label": e["label"],
                    "offset": e["offset"],
                    "width": e["width"],
                    "d_f3": e["d_f3"],
                    "d_f5": e["d_f5"],
                    "ks_mean": e["ks_mean"],
                    "mmd2": {key: e["mmd2"][key] for key in ("mean", "std", "n_a_mean", "n_b")},
                }
                for e in zr["bootstrap"]["per_cell"]
            ],
        },
    }
    compact["bootstrap"]["per_metric_counts"] = {
        key: int(np.count_nonzero(~np.isnan(np.asarray(val["values"], dtype=float))))
        for key, val in zr["bootstrap"]["per_metric"].items()
    }
    write_json(VERIFY / "H2_zero_reference.json", compact)
    written.append("H2_zero_reference.json")

    # Robustness: largest cells, one MMD^2 at 20000 points vs the 5000-point
    # a_to_b value from the same halves.
    entries = [e for e in zr["halves"]["a_to_b"]["cells"] if e["N_truth"] > 0]
    top = sorted(entries, key=lambda e: e["N_truth"], reverse=True)[:8]
    robust = []
    for entry in top:
        cell = int(entry["cell"])
        cloud_a = cell_cloud(a, cell)
        cloud_b = cell_cloud(b, cell)
        t0 = time.perf_counter()
        mmd20 = M.mmd2(cloud_a, cloud_b, seed=SEED, max_points=MMD_ROBUST)
        dt20 = time.perf_counter() - t0
        robust.append({
            "cell": cell,
            "label": grid.cell_label(cell),
            "n_truth": int(entry["N_truth"]),
            "mmd2_5000": entry["mmd2"]["mmd2"],
            "mmd2_20000": mmd20["mmd2"],
            "ratio_20000_over_5000": (
                None if entry["mmd2"]["mmd2"] in (None, 0.0)
                else float(mmd20["mmd2"]) / float(entry["mmd2"]["mmd2"])
            ),
            "bandwidth_5000": entry["mmd2"]["bandwidth"],
            "bandwidth_20000": mmd20["bandwidth"],
            "n_a_5000": entry["mmd2"]["n_a"],
            "n_b_5000": entry["mmd2"]["n_b"],
            "n_a_20000": mmd20["n_a"],
            "n_b_20000": mmd20["n_b"],
            "seconds": round(dt20, 3),
        })
    write_json(VERIFY / "H2_mmd_robustness.json", {
        "seed": SEED,
        "mmd_max_points_5000": MMD_CAP,
        "mmd_max_points_20000": MMD_ROBUST,
        "cells": robust,
    })
    written.append("H2_mmd_robustness.json")

    pair_path = VERIFY / "H2_pair_probe.json"
    timing = json.loads((VERIFY / "H2_timing.json").read_text(encoding="utf-8"))
    if pair_path.exists():
        pair_old = json.loads(pair_path.read_text(encoding="utf-8"))
    else:
        pair_old = {}
    pair_old.update({
        "val_pairs": timing.get("pairs"),
        "val_halves": {"n_a": split["n_a"], "n_b": split["n_b"]},
        "seed": SEED,
        "pair_key": "event_index * 32 + muon_index",
    })
    write_json(pair_path, pair_old)
    written.append("H2_pair_probe.json")
    return written


def assemble() -> dict:
    spec = {
        "step": "H2",
        "produced_by": "metrics",
        "dataset": "sim12353_muons_v1",
        "seed": SEED,
        "filters": {
            "default": "pass_dxy == 1 (residual definition B, T3 R4)",
            "train": "split == 0 and pass_dxy == 1",
            "val": "split == 1 and pass_dxy == 1",
            "test": "not read",
        },
        "api": {},
        "grids": {
            "d4": M.GRID_D4.describe(),
            "fine": M.GRID_FINE.describe(),
        },
        "formulas": {
            "r_k": "gen_pt / reco_pt - 1",
            "d_eta": "gen_eta - reco_eta",
            "d_phi": "fold_phi(gen_phi - reco_phi) into (-pi, pi]",
            "med": "np.percentile(values, 50) (linear)",
            "sigma68": "(q84 - q16) / 2",
            "sigma_IQR": "(q75 - q25) / 1.349",
            "f3": "mean(|v - med| > 3 * sigma68); f3 = f5 = 0 when sigma68 == 0",
            "f5": "mean(|v - med| > 5 * sigma68)",
            "offset": "(med_model - med_truth) / sigma68_truth",
            "width": "sigma68_model / sigma68_truth",
            "d_f3": "f3_model - f3_truth",
            "d_f5": "f5_model - f5_truth",
            "ks": "scipy.stats.ks_2samp(model, truth), two-sided",
            "mmd2": "biased squared MMD with Gaussian kernel exp(-||x-y||^2 / (2*b^2))",
            "bandwidth": "median pairwise Euclidean distance of the truth-side cloud (capped subsample)",
            "bootstrap": "event-level multinomial counts over events; fixed truth_a reference",
        },
        "mmd": {
            "estimator": "biased",
            "kernel": "gaussian",
            "dim": 3,
            "compare_cells_max_points": MMD_CAP,
            "bootstrap_max_points": MMD_CAP,
            "robustness_max_points": MMD_ROBUST,
            "bandwidth_cap": 4096,
            "note": "both the model side and the zero-reference bootstrap use the same mmd_max_points; the 20000-point run is a single-shot robustness check on the largest cells only",
        },
        "bootstrap": {
            "n_boot": 50,
            "resampling_unit": "event",
            "fixed_reference": "truth_a; resampled source truth_b",
            "variance_note": "the fixed-reference bootstrap measures one-sided sampling variance of truth_b; the difference of two independent samples has about 2x that variance, so z scores are inflated by about sqrt(2) (H4 should keep this in mind)",
            "per_cell": True,
        },
        "val_split_correction": {
            "task_book_rule": "split val events into event % 2 == 0 / == 1",
            "problem": "val is defined by event % 10 == 1 in sim12353, so every val event is odd and event % 2 is constant",
            "actual_rule": "(event % 20) < 10 (event % 20 == 1) versus (event % 20) >= 10 (event % 20 == 11)",
            "deterministic": True,
        },
        "tests": {
            "file": "C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/unit/test_metrics.py",
            "command": "C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe -m pytest repo/tests/unit/test_metrics.py -q",
            "result": "20 passed, 2 warnings",
            "seconds": 7.47,
            "detections": [
                {"case": "null model", "assertion": "at least 20 cells with N_truth,N_model >= 50 and boot std > 0; |offset - boot mean| <= 2*boot std for >= 60% of them (measured 16/22 = 0.73)", "why": "fixed-reference bootstrap is one-sided (sqrt(2) inflated z); 2-sigma coverage is about 84% for a two-sample zero"},
                {"case": "offset", "assertion": "shift 0.01 = 0.5*sigma68; summary.offset.median > 0.3 and max > 1.0 (measured median 0.50)", "why": "a 0.5 sigma shift gives offset ~0.5 per cell; small cells add noise so min is not asserted"},
                {"case": "width", "assertion": "scale 1.5; summary.width.median in (1.35, 1.75) (measured 1.50)", "why": "median over 40 cells is robust against small-cell ratio noise"},
                {"case": "thick tails", "assertion": "6% of rows shifted by +-0.2 (~10 sigma); summary.d_f3.median > 0.04 and d_f5.median > 0.03 (realized ~0.06)", "why": "Gaussian f3 ~ 0.0027, f5 ~ 0; 6% ten-sigma outliers put ~6% beyond both thresholds"},
                {"case": "phi dependence", "assertion": "plus 0.02 for phi > 0; phi profile bins with N >= 30 have median range > 0.015 and positive-phi mean > negative-phi mean + 0.015", "why": "12-bin phi profile resolves the step directly"},
                {"case": "edge inputs", "assertion": "empty, all-NaN, single-point and mismatched inputs return N=0/None without raising", "why": "runner must not crash on empty cells"},
            ],
        },
        "notes": [
            "The frozen contract mentions repo/src/otus_fastsim/metrics/ (directory); this step implements a single module repo/src/otus_fastsim/metrics.py as required by task-2 and the task book.",
            "mmd2 returns extra fields bandwidth_n and dim in addition to the frozen keys; mmd2_3d exposes dim.",
            "compare_cells keeps only truth cells with N > 0; the per-cell mmd2 is a single MMD^2, not a bootstrap distribution (the distribution lives in bootstrap_perfect_model/zero_reference per_cell).",
            "profiles eta section bins by the grid's own eta bins (fine grid: 12 bins) split by charge; the phi section bins by the 4 main |eta| bins of eta_edges and charge.",
            "val is defined by event % 10 == 1; the event % 2 split degenerates, hence the event % 20 correction.",
            "cell_stats.n_used counts rows inside the grid only; the outside bucket is reported separately, so n_used + outside.N is the total number of finite residual rows.",
            "bootstrap_perfect_model/zero_reference use a fixed reference sample (truth_a) and only resample the source (truth_b); the resulting spread is one-sided and the z scores of a model-vs-truth comparison are inflated by about sqrt(2).",
        ],
    }
    import inspect
    for name in (
        "cell_index", "residuals", "sample_stats", "cell_stats", "ks_1d", "mmd2",
        "mmd2_3d", "compare_cells", "bootstrap_perfect_model", "zero_reference",
        "profiles", "pair_metrics",
    ):
        fn = getattr(M, name)
        spec["api"][name] = {
            "signature": str(inspect.signature(fn)),
            "doc": (inspect.getdoc(fn) or "").splitlines()[0] if inspect.getdoc(fn) else "",
        }
    for fname, key in (
        ("H2_golden_check.json", "self_check_golden"),
        ("H2_timing.json", "timing"),
        ("H2_zero_reference.json", "zero_reference_40_cells"),
        ("H2_mmd_robustness.json", "mmd_robustness"),
        ("H2_pair_probe.json", "pairs"),
    ):
        path = VERIFY / fname
        if path.exists():
            spec[key] = json.loads(path.read_text(encoding="utf-8"))
    timing = spec.get("timing") or {}
    zero = spec.get("zero_reference_40_cells") or {}
    robust = spec.get("mmd_robustness") or {}
    spec["timing_seconds"] = {
        "compare_cells_a_to_b": (timing.get("halves") or {}).get("a_to_b_seconds"),
        "compare_cells_b_to_a": (timing.get("halves") or {}).get("b_to_a_seconds"),
        "bootstrap_fixed_prep": (timing.get("bootstrap_components") or {}).get("fixed_prep_seconds"),
        "bootstrap_per_boot": (timing.get("bootstrap_components") or {}).get("per_boot_seconds"),
        "bootstrap_n_boot_1": (timing.get("bootstrap_components") or {}).get("n_boot_1_seconds"),
        "bootstrap_n_boot_3": (timing.get("bootstrap_components") or {}).get("n_boot_3_seconds"),
        "zero_reference_n_boot_50_projected": (timing.get("bootstrap_components") or {}).get("projected_n_boot_50_seconds"),
        "zero_reference_n_boot_50_measured": zero.get("seconds"),
        "zero_reference_n_boot": zero.get("n_boot"),
        "zero_reference_mmd_max_points": zero.get("mmd_max_points"),
        "mmd_5000_largest_cell": ((timing.get("largest_cell") or {}).get("mmd_5000") or {}).get("seconds"),
        "mmd_20000_largest_cell": ((timing.get("largest_cell") or {}).get("mmd_20000") or {}).get("seconds"),
        "profiles_fine": (timing.get("profiles_fine") or {}).get("seconds"),
        "robustness_cells": len(robust.get("cells") or []),
    }
    spec["cache"] = {
        "dir": str(CACHE.relative_to(ROOT)),
        **{k: v for k, v in json.loads((CACHE / "meta.json").read_text(encoding="utf-8")).items()
           if k in ("counts", "build_seconds", "train_rk_n", "val_rk_n")},
    }
    write_json(VERIFY / "H2_metrics_spec.json", spec)
    return spec


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True,
                        choices=["cache", "golden", "timing", "full", "pairs", "assemble", "all"])
    args = parser.parse_args()
    if args.stage in ("cache", "all"):
        build_cache()
    if args.stage in ("golden", "all"):
        golden_check()
    if args.stage in ("timing", "all"):
        timing_stage()
    if args.stage == "full":
        full_stage()
    if args.stage == "assemble":
        assemble()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
