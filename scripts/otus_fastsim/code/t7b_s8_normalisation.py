#!/usr/bin/env python
"""T7b S8: Bprime train/val normalisation statistics for the KSIM models.

Reads the 8 shards of work/datasets/sim12353_muons_v1, selects the Bprime
caliber (dR < 0.01 and pass_dxy == 1) for the train (split == 0) and val
(split == 1) splits, and writes

  * work/derived/caliber_Bprime/ksim_normalisation_v1.json
        condition mean/std, global sigma68 and medians per residual component,
        row counts and provenance;
  * work/derived/caliber_Bprime/ksim/train_targets_std.npy  (N, 3) float32
    work/derived/caliber_Bprime/ksim/train_conditions_std.npy (N, 5) float32
    work/derived/caliber_Bprime/ksim/val_targets_std.npy    (N, 3) float32
    work/derived/caliber_Bprime/ksim/val_conditions_std.npy (N, 5) float32
        the standardised residual targets r / sigma68 and the standardised
        condition (q, 1/pT, eta, sin(phi), cos(phi));
  * repo/artifacts/ksim/normalisation_v1.json (small copy, tracked).

The residual definitions mirror otus_fastsim.metrics.residuals and the
standardisation conventions of PREREG_G2 v1.2 section 3.3.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASET = Path(r"D:\otus_program_data\otus_fastsim\datasets") / "sim12353_muons_v1"
DERIVED = Path(r"D:\otus_program_data\otus_fastsim\derived") / "caliber_Bprime" / "ksim"
OUT_JSON = Path(r"D:\otus_program_data\otus_fastsim\derived") / "caliber_Bprime" / "ksim_normalisation_v1.json"
ARTIFACT = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "ksim" / "normalisation_v1.json"

DR_MAX_PRIME = 0.01
SCHEMA = "t7b_ksim_normalisation/v1"


def fold_phi(phi: np.ndarray) -> np.ndarray:
    wrapped = np.mod(phi + np.pi, 2.0 * np.pi) - np.pi
    return np.where(wrapped <= -np.pi, np.pi, wrapped)


def git_state() -> dict:
    repo = ROOT / "repo"

    def run(args):
        done = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True
        )
        return (done.stdout or "").strip()

    return {"commit": run(["rev-parse", "HEAD"]), "dirty": bool(run(["status", "--porcelain"]))}


def select(arrays: dict, split: int) -> np.ndarray:
    keep = (
        (arrays["split"] == split)
        & (arrays["pass_dxy"] == 1)
        & (arrays["dR"] < DR_MAX_PRIME)
    )
    return np.flatnonzero(keep)


def part_arrays(path: Path) -> dict:
    with np.load(path, mmap_mode="r") as data:
        return {
            key: np.asarray(data[key])
            for key in (
                "split",
                "pass_dxy",
                "dR",
                "gen_pt",
                "gen_eta",
                "gen_phi",
                "gen_charge",
                "reco_pt",
                "reco_eta",
                "reco_phi",
            )
        }


def residuals(arrays: dict, index: np.ndarray) -> np.ndarray:
    gen_pt = arrays["gen_pt"][index].astype(np.float64)
    gen_eta = arrays["gen_eta"][index].astype(np.float64)
    gen_phi = arrays["gen_phi"][index].astype(np.float64)
    reco_pt = arrays["reco_pt"][index].astype(np.float64)
    reco_eta = arrays["reco_eta"][index].astype(np.float64)
    reco_phi = arrays["reco_phi"][index].astype(np.float64)
    r_k = gen_pt / reco_pt - 1.0
    d_eta = reco_eta - gen_eta
    d_phi = fold_phi(reco_phi - gen_phi)
    return np.stack([r_k, d_eta, d_phi], axis=-1)


def conditions(arrays: dict, index: np.ndarray) -> np.ndarray:
    gen_pt = arrays["gen_pt"][index].astype(np.float64)
    gen_eta = arrays["gen_eta"][index].astype(np.float64)
    gen_phi = arrays["gen_phi"][index].astype(np.float64)
    gen_q = arrays["gen_charge"][index].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        one_over_pt = np.where(gen_pt > 0.0, 1.0 / gen_pt, 0.0)
    return np.stack(
        [gen_q, one_over_pt, gen_eta, np.sin(gen_phi), np.cos(gen_phi)], axis=-1
    )


def sigma68(values: np.ndarray) -> float:
    p16, p50, p84 = np.percentile(values, [16.0, 50.0, 84.0])
    return float((p84 - p16) / 2.0)


def main() -> int:
    started = time.time()
    parts = sorted(DATASET.glob("part-*.npz"))
    if not parts:
        raise SystemExit("no shards under %s" % DATASET)
    per_part = []
    train_res, train_cond, val_res, val_cond = [], [], [], []
    for path in parts:
        arrays = part_arrays(path)
        row = {"part": path.name, "n_rows": int(arrays["split"].shape[0])}
        for split, name, res_list, cond_list in (
            (0, "train", train_res, train_cond),
            (1, "val", val_res, val_cond),
        ):
            index = select(arrays, split)
            res_list.append(residuals(arrays, index).astype(np.float32))
            cond_list.append(conditions(arrays, index).astype(np.float32))
            row[name] = int(index.size)
        per_part.append(row)
        print("[normalisation] %s train=%d val=%d" % (path.name, row["train"], row["val"]), flush=True)

    train_r = np.concatenate(train_res, axis=0)
    train_c = np.concatenate(train_cond, axis=0)
    val_r = np.concatenate(val_res, axis=0)
    val_c = np.concatenate(val_cond, axis=0)
    del train_res, train_cond, val_res, val_cond

    cond_mean = train_c.astype(np.float64).mean(axis=0)
    cond_std = train_c.astype(np.float64).std(axis=0, ddof=0)
    if np.any(cond_std <= 0.0):
        raise SystemExit("non-positive condition standard deviation: %s" % cond_std.tolist())
    sigma = np.array(
        [sigma68(train_r[:, i].astype(np.float64)) for i in range(3)], dtype=np.float64
    )
    medians = np.array(
        [float(np.percentile(train_r[:, i].astype(np.float64), 50.0)) for i in range(3)]
    )
    if np.any(sigma <= 0.0):
        raise SystemExit("non-positive sigma68: %s" % sigma.tolist())

    payload = {
        "schema": SCHEMA,
        "task": "T7b S8: KSIM normalisation from the Bprime train split",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "name": "sim12353_muons_v1",
            "path": str(DATASET.relative_to(ROOT)),
            "caliber": "Bprime",
            "caliber_rule": "dR < 0.01 and pass_dxy == 1",
            "split_rule": "train = event % 10 not in {0, 1}; val = event % 10 == 1",
            "shards": len(parts),
            "per_part": per_part,
        },
        "n_rows": {"train": int(train_r.shape[0]), "val": int(val_r.shape[0])},
        "condition": {
            "names": ["q", "one_over_pt", "eta", "sin_phi", "cos_phi"],
            "source": "generator-level kinematics and charge",
            "mean": cond_mean.tolist(),
            "std": cond_std.tolist(),
            "std_ddof": 0,
        },
        "sigma68": sigma.tolist(),
        "median": medians.tolist(),
        "components": ["r_k", "d_eta", "d_phi"],
        "definitions": {
            "r_k": "gen_pt / reco_pt - 1",
            "d_eta": "reco_eta - gen_eta",
            "d_phi": "fold(reco_phi - gen_phi) with fold into (-pi, pi]",
            "sigma68": "(p84 - p16) / 2 on the Bprime train split",
        },
        "standardisation": {
            "targets": "r / sigma68 per component (float32)",
            "condition": "(raw - mean) / std (float32)",
            "asinh_pre_transform": "asinh applied to the first standardised component for N2/N4/N6/N8",
        },
        "arrays": {
            "train_targets_std": "D:/otus_program_data/otus_fastsim/derived/caliber_Bprime/ksim/train_targets_std.npy",
            "train_conditions_std": "D:/otus_program_data/otus_fastsim/derived/caliber_Bprime/ksim/train_conditions_std.npy",
            "val_targets_std": "D:/otus_program_data/otus_fastsim/derived/caliber_Bprime/ksim/val_targets_std.npy",
            "val_conditions_std": "D:/otus_program_data/otus_fastsim/derived/caliber_Bprime/ksim/val_conditions_std.npy",
        },
        "provenance": {
            "git": git_state(),
            "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7b_s8_normalisation.py",
            "seconds": None,
        },
    }

    DERIVED.mkdir(parents=True, exist_ok=True)
    np.save(DERIVED / "train_targets_std.npy", (train_r / sigma.astype(np.float32)).astype(np.float32))
    np.save(DERIVED / "train_conditions_std.npy", ((train_c - cond_mean.astype(np.float32)) / cond_std.astype(np.float32)).astype(np.float32))
    np.save(DERIVED / "val_targets_std.npy", (val_r / sigma.astype(np.float32)).astype(np.float32))
    np.save(DERIVED / "val_conditions_std.npy", ((val_c - cond_mean.astype(np.float32)) / cond_std.astype(np.float32)).astype(np.float32))

    payload["provenance"]["seconds"] = round(time.time() - started, 3)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "train": int(train_r.shape[0]),
                "val": int(val_r.shape[0]),
                "sigma68": sigma.tolist(),
                "cond_std": cond_std.tolist(),
                "seconds": payload["provenance"]["seconds"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
