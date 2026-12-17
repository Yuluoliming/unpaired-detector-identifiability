"""Lead 独立核查脚本（T6）：用 train 口径 B 的 npz 复算 B0 参数表，并与 golden 全样本统计交叉核对。

这是 Lead 自己写的核查路径，不依赖 b0 的参数生成脚本；只读 work/datasets 与 repo/artifacts。

用法（repo/.venv/Scripts/python.exe）：
    python code/t6_verify.py --params
    python code/t6_verify.py --params --shards 1        # 只读前 1 个分片，快速冒烟
输出：verify/T6/verify_b0_params.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
sys.path.insert(0, str(REPO / "src"))

DATASET = "sim12353_muons_v1"
DATASET_DIR = Path(r"D:\otus_program_data\otus_fastsim\datasets") / DATASET
PARAMS = REPO / "artifacts" / "b0_gauss_params_v1.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6" / "verify_b0_params.json"
GOLDEN = DATASET_DIR / "golden_values.json"

COLS = ("gen_pt", "gen_eta", "gen_phi", "gen_charge", "reco_pt", "reco_eta", "reco_phi", "pass_dxy", "split")
COMPONENTS = ("r_k", "d_eta", "d_phi")


def wrap_to_pi(values: np.ndarray) -> np.ndarray:
    return (values + np.pi) % (2.0 * np.pi) - np.pi


def stats(values: np.ndarray) -> dict:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"N": 0, "med": None, "sigma68": None}
    med = float(np.percentile(values, 50))
    q16, q84 = np.percentile(values, (16, 84))
    return {"N": int(values.size), "med": med, "sigma68": float((q84 - q16) / 2.0)}


def cell_index(pt, eta, q, eta_edges, pt_edges):
    eta_abs = np.abs(np.asarray(eta, dtype=np.float64))
    eta_bin = np.searchsorted(np.asarray(eta_edges, dtype=np.float64)[1:-1], eta_abs, side="right")
    pt_bin = np.searchsorted(np.asarray(pt_edges, dtype=np.float64)[1:-1], np.asarray(pt, dtype=np.float64), side="right")
    q_bit = (np.asarray(q) != 1).astype(np.int64)
    n_pt = len(pt_edges) - 1
    base = eta_bin.astype(np.int64) * n_pt + pt_bin.astype(np.int64)
    outside = (
        (eta_abs >= float(eta_edges[-1]))
        | (np.asarray(pt) < float(pt_edges[0]))
        | (np.asarray(pt) >= float(pt_edges[-1]))
    )
    n_cells = 2 * (len(eta_edges) - 1) * n_pt
    return np.where(outside, n_cells + q_bit, base * 2 + q_bit), n_cells


def close(a: float | None, b: float | None, *, rel: float = 1e-6, abs_: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= abs_ + rel * abs(b)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", action="store_true", required=True)
    ap.add_argument("--shards", type=int, default=8, help="只读前 N 个分片（快速冒烟用）")
    args = ap.parse_args()

    t0 = time.perf_counter()
    params = json.loads(PARAMS.read_text(encoding="utf-8"))
    grid = params["grid"]
    eta_edges = [float(v) for v in grid["eta_edges"]]
    pt_edges = [float(v) for v in grid["pt_edges"]]
    n_cells = int(grid["n_cells"])
    outside_index = int(grid["outside_index"])
    if outside_index != n_cells:
        raise SystemExit("params grid outside_index != n_cells")

    acc = {(comp, cell): [] for comp in COMPONENTS for cell in range(n_cells)}
    acc.update({(comp, cell): [] for comp in COMPONENTS for cell in range(n_cells, n_cells + 2)})

    n_rows = 0
    n_pass = 0
    overall = {comp: [] for comp in COMPONENTS}
    shard_paths = sorted(DATASET_DIR.glob("part-*.npz"))[: args.shards]
    for path in shard_paths:
        z = np.load(path)
        split = z["split"]
        pass_dxy = z["pass_dxy"]
        n_rows += int(split.size)
        sel = (split == 0) & (pass_dxy == 1)
        n_pass += int(sel.sum())
        gen_pt = z["gen_pt"][sel].astype(np.float64)
        gen_eta = z["gen_eta"][sel].astype(np.float64)
        gen_phi = z["gen_phi"][sel].astype(np.float64)
        gen_charge = z["gen_charge"][sel]
        reco_pt = z["reco_pt"][sel].astype(np.float64)
        reco_eta = z["reco_eta"][sel].astype(np.float64)
        reco_phi = z["reco_phi"][sel].astype(np.float64)
        del z

        values = {
            "r_k": gen_pt / reco_pt - 1.0,
            "d_eta": reco_eta - gen_eta,
            "d_phi": wrap_to_pi(reco_phi - gen_phi),
        }
        cells, _ = cell_index(gen_pt, gen_eta, gen_charge, eta_edges, pt_edges)

        order = np.argsort(cells, kind="stable")
        cells_sorted = cells[order]
        uniq, start = np.unique(cells_sorted, return_index=True)
        for i, cell in enumerate(uniq):
            stop = start[i + 1] if i + 1 < start.size else cells.size
            idx = order[start[i]:stop]
            for comp in COMPONENTS:
                acc[(comp, int(cell))].append(values[comp][idx])
        for comp in COMPONENTS:
            overall[comp].append(values[comp])
        print(f"[shard] {path.name}: selected {sel.sum():,} (of {split.size:,})", flush=True)

    by_cell = {cell: {comp: (np.concatenate(acc[(comp, cell)]) if acc[(comp, cell)] else np.empty(0)) for comp in COMPONENTS} for cell in range(n_cells)}
    outside = {
        q: {comp: (np.concatenate(acc[(comp, n_cells + bit)]) if acc[(comp, n_cells + bit)] else np.empty(0)) for comp in COMPONENTS}
        for q, bit in ((1, 0), (-1, 1))
    }

    param_cells = {int(c["cell"]): c for c in params["cells"]}
    max_abs_dmed = {comp: 0.0 for comp in COMPONENTS}
    max_rel_dsigma = {comp: 0.0 for comp in COMPONENTS}
    med_mismatch = []
    sigma_mismatch = []
    count_mismatch = []
    checked = 0

    # params 的统计量按（可能合并的）组计算，同组成员共享同一组统计量与组 n；
    # 因此按组把原始格的残差拼接后与 params 对比，而不是逐格比自己的统计量。
    groups: dict[tuple[int, ...], dict] = {}
    for cell in range(n_cells):
        entry = param_cells.get(cell)
        if entry is None:
            med_mismatch.append({"cell": cell, "reason": "missing in params"})
            continue
        key = tuple(int(v) for v in entry.get("merged_from", [cell]))
        groups.setdefault(key, entry)
    group_mismatch = {"n_single": 0, "n_merged": 0}
    for key, entry in groups.items():
        checked += len(key)
        if len(key) == 1:
            group_mismatch["n_single"] += 1
        else:
            group_mismatch["n_merged"] += 1
        merged_values = {comp: (np.concatenate([by_cell[g][comp] for g in key]) if key else np.empty(0)) for comp in COMPONENTS}
        for comp in COMPONENTS:
            got = stats(merged_values[comp])
            want = entry["params"][comp]
            if got["N"]:
                max_abs_dmed[comp] = max(max_abs_dmed[comp], float(abs(got["med"] - want["med"])))
            if not close(got["med"], want["med"]):
                med_mismatch.append({"cells": list(key), "comp": comp, "got": got["med"], "want": want["med"]})
            if got["N"] and want["sigma68"]:
                rel = abs(got["sigma68"] - want["sigma68"]) / abs(want["sigma68"])
                max_rel_dsigma[comp] = max(max_rel_dsigma[comp], rel)
                if not close(got["sigma68"], want["sigma68"], rel=1e-6, abs_=1e-12):
                    sigma_mismatch.append({"cells": list(key), "comp": comp, "got": got["sigma68"], "want": want["sigma68"]})
        if got_n := int(stats(merged_values["r_k"])["N"]):
            if got_n != int(entry.get("n", -1)):
                count_mismatch.append({"cells": list(key), "got": got_n, "want": int(entry.get("n", -1))})

    outside_check = {}
    for q, bit in ((1, 0), (-1, 1)):
        want = params["outside"][bit]
        got = {comp: stats(outside[q][comp]) for comp in COMPONENTS}
        outside_check[q] = {
            "n_got": got["r_k"]["N"],
            "n_want": int(want.get("n", -1)),
            "components": {
                comp: {"got": got[comp], "want": want["params"][comp], "ok": got[comp]["N"] == 0 or (close(got[comp]["med"], want["params"][comp]["med"]) and close(got[comp]["sigma68"], want["params"][comp]["sigma68"]))}
                for comp in COMPONENTS
            },
        }

    overall_stats = {comp: stats(np.concatenate(overall[comp])) if overall[comp] else stats(np.empty(0)) for comp in COMPONENTS}
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    samples = golden["r_k"]["samples"]
    golden_all = samples["pass_dxy_eq_1"]["all"]
    golden_ok = {key: close(overall_stats["r_k"][key], golden_all[key], rel=1e-6, abs_=1e-12) for key in ("med", "sigma68")}

    verdict = (
        "pass"
        if not med_mismatch and not sigma_mismatch and not count_mismatch
        and all(v["components"][c]["ok"] for v in outside_check.values() for c in COMPONENTS)
        and all(golden_ok.values())
        else "fail"
    )
    out = {
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t6_verify.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": DATASET,
        "dataset_dir": str(DATASET_DIR),
        "shards_read": [p.name for p in shard_paths],
        "cut": "pass_dxy_eq_1",
        "split": "train",
        "n_rows_scanned": n_rows,
        "n_rows_train_pass_b": n_pass,
        "params": {"path": str(PARAMS), "model_id": params.get("model_id"), "params_version": params.get("params_version"), "n_cells": n_cells},
        "cells": {
            "n_checked": checked,
            "n_groups_single": group_mismatch["n_single"],
            "n_groups_merged": group_mismatch["n_merged"],
            "max_abs_dmed": max_abs_dmed,
            "max_rel_dsigma68": max_rel_dsigma,
            "n_med_mismatch": len(med_mismatch),
            "n_sigma68_mismatch": len(sigma_mismatch),
            "n_count_mismatch": len(count_mismatch),
            "med_mismatch_examples": med_mismatch[:10],
            "sigma68_mismatch_examples": sigma_mismatch[:10],
            "count_mismatch_examples": count_mismatch[:10],
        },
        "outside": outside_check,
        "overall_r_k": {"computed": overall_stats["r_k"], "golden_train_all": {k: golden_all[k] for k in ("N", "med", "sigma68", "f3", "f5")}, "match": golden_ok},
        "verdict": verdict,
        "runtime_s": round(time.perf_counter() - t0, 2),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("verdict", "runtime_s")}, ensure_ascii=False))
    print(json.dumps(out["cells"], ensure_ascii=False)[:1500])
    print(json.dumps(out["overall_r_k"], ensure_ascii=False))
    return 0 if verdict == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
