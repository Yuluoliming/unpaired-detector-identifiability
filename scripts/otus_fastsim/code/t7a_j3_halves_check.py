# -*- coding: utf-8 -*-
"""Two-half kinematics check for the val split (T7a J3 deliverable).

Compares the A half (event % 20 == 1) and the B half (event % 20 == 11) of the
val split of work/datasets/sim12353_muons_v1 on gen pT / gen eta / gen phi /
charge, for all val rows and for the cut-B rows (pass_dxy == 1, the evaluation
baseline).  Writes verify/T7a/J3_halves_check.json.

Run from the repo directory:
  .\.venv\Scripts\python.exe ..\code\t7a_j3_halves_check.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1] / "repo"
WORKSPACE = REPO.parent
DS = WORKSPACE / "work" / "datasets" / "sim12353_muons_v1"
OUT = WORKSPACE / "verify" / "T7a" / "J3_halves_check.json"
SYSPATH = REPO / "src"
sys.path.insert(0, str(SYSPATH))

from otus_fastsim import metrics as M  # noqa: E402

COLUMNS = ("event", "run", "luminosityBlock", "split", "pass_dxy",
           "gen_pt", "gen_eta", "gen_phi", "gen_charge")
SEED = 20261106


def git_info():
    def run(*args):
        try:
            return subprocess.run(
                ["git", "-C", str(REPO), *args],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except Exception:
            return None

    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}


def load_val():
    manifest = json.loads((DS / "manifest.json").read_text(encoding="utf-8"))
    arrays = {k: [] for k in COLUMNS}
    shards = manifest["shards"]
    for shard in shards:
        with np.load(DS / shard["file"], allow_pickle=False) as z:
            split = z["split"]
            keep = split == 1
            for k in COLUMNS:
                arrays[k].append(np.asarray(z[k])[keep])
            print("shard {}: selected {}".format(shard["file"], int(keep.sum())),
                  file=sys.stderr)
    data = {k: np.concatenate(v) for k, v in arrays.items()}
    return manifest, data


def charge_block(q_a, q_b):
    n_a = int(q_a.size)
    n_b = int(q_b.size)
    p_a = float(np.mean(q_a == 1))
    p_b = float(np.mean(q_b == 1))
    p_pool = (p_a * n_a + p_b * n_b) / float(n_a + n_b)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    return {
        "n_a": n_a,
        "n_b": n_b,
        "n_plus_a": int(np.sum(q_a == 1)),
        "n_plus_b": int(np.sum(q_b == 1)),
        "frac_plus_a": p_a,
        "frac_plus_b": p_b,
        "frac_plus_diff_a_minus_b": p_a - p_b,
        "pooled_frac_plus": p_pool,
        "se_diff": se,
        "z_diff": float((p_a - p_b) / se) if se > 0 else None,
    }


def variant_block(name, mask, data):
    a = mask & (data["event"] % 20 == 1)
    b = mask & (data["event"] % 20 == 11)
    n_a = int(a.sum())
    n_b = int(b.sum())
    out = {
        "name": name,
        "n_rows": int(mask.sum()),
        "n_a": n_a,
        "n_b": n_b,
        "n_a_minus_b": n_a - n_b,
        "n_events_a": int(np.unique(data["event"][a]).size),
        "n_events_b": int(np.unique(data["event"][b]).size),
        "overlap_rows": int(np.sum(a & b)),
        "charge": charge_block(data["gen_charge"][a], data["gen_charge"][b]),
        "variables": {},
    }
    for var in ("gen_pt", "gen_eta", "gen_phi"):
        va = np.asarray(data[var][a], dtype=np.float64)
        vb = np.asarray(data[var][b], dtype=np.float64)
        ks = M.ks_1d(va, vb)
        out["variables"][var] = {
            "ks": ks,
            "median_a": float(np.median(va)),
            "median_b": float(np.median(vb)),
            "mean_a": float(np.mean(va)),
            "mean_b": float(np.mean(vb)),
            "mean_diff_a_minus_b": float(np.mean(va) - np.mean(vb)),
        }
    ks_values = {var: out["variables"][var]["ks"]["statistic"]
                 for var in ("gen_pt", "gen_eta", "gen_phi")}
    kmax_var = max(ks_values, key=ks_values.get)
    out["ks_max"] = {"variable": kmax_var, "statistic": ks_values[kmax_var]}
    out["ks_expected_5pct_threshold"] = 1.36 * math.sqrt(
        1.0 / n_a + 1.0 / n_b)
    return out


def main() -> int:
    t0 = time.time()
    manifest, data = load_val()
    val = data["split"] == 1
    pass_b = val & (data["pass_dxy"] == 1)
    report = {
        "schema": "t7a_halves_check/v1",
        "task": "T7a J3 two-half kinematics check (val split)",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j3_halves_check.py",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git": git_info(),
        "seed": SEED,
        "dataset": {
            "name": manifest.get("dataset"),
            "path": "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1",
            "manifest_sha256": __import__("hashlib").sha256(
                (DS / "manifest.json").read_bytes()).hexdigest(),
            "split": "val (split column == 1)",
            "columns": list(COLUMNS),
            "n_shards": len(manifest["shards"]),
        },
        "split_rule": ("A: event % 20 == 1; B: event % 20 == 11; "
                       "literal event number, independent of the split column"),
        "variants": {},
        "notes": [
            "KS p-values are not meaningful at this sample size; the KS "
            "statistic is reported as an effect size and compared with the "
            "5% two-sample threshold 1.36*sqrt(1/n_A + 1/n_B).",
            "gen kinematics are generator-level, so the cut-B variant differs "
            "from all-val only through the |dxy| selection of reco tracks.",
        ],
    }
    report["variants"]["val_all_rows"] = variant_block("val_all_rows", val, data)
    report["variants"]["cut_B"] = variant_block("cut_B", pass_b, data)
    v = report["variants"]
    report["summary"] = {
        "ks_max_val_all_rows": v["val_all_rows"]["ks_max"],
        "ks_max_cut_B": v["cut_B"]["ks_max"],
        "charge_z_abs_max": max(abs(v["val_all_rows"]["charge"]["z_diff"]),
                                abs(v["cut_B"]["charge"]["z_diff"])),
        "n_rows_val_all_rows": v["val_all_rows"]["n_rows"],
        "n_rows_cut_B": v["cut_B"]["n_rows"],
    }
    report["timing_seconds"] = {"total": float(time.time() - t0)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    print(json.dumps(report["summary"], indent=1))
    print("out", OUT, "seconds", report["timing_seconds"]["total"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
