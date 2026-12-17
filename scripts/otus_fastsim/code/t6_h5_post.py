"""H5 post-processing: merge cut-A 40-cell table with the zero reference and fix metadata.

Reads verify/T6/H5_cut_sensitivity.json and writes
  - verify/T6/H5_cell_summary_40.csv (offset/width/d_f3/d_f5/ks/mmd2 + zero mean/std + z/ratio)
  - patched H5_cut_sensitivity.json:
      params_cut_a.cut_n_used (sum of computation.shards[*].rows_used; the cached params
      file has cut.n_used = 0 because t6_h3_params.compute_params does not fill it)
      params_cut_a.cut_n_used_note

Usage: repo/.venv/Scripts/python.exe code/t6_h5_post.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6"
JSON_PATH = VERIFY / "H5_cut_sensitivity.json"
CSV_PATH = VERIFY / "H5_cell_summary_40.csv"
PARAMS_A = VERIFY / "cache_h5" / "b0_gauss_params_cut_a.json"

CSV_COLUMNS = [
    "cell", "label", "eta_bin", "pt_bin", "q", "N_truth", "N_model",
    "truth_med", "truth_sigma68", "model_med", "model_sigma68",
    "offset", "width", "d_f3", "d_f5",
    "ks_r_k", "ks_d_eta", "ks_d_phi", "mmd2",
    "zero_offset_mean", "zero_offset_std", "z_offset", "ratio_offset",
    "zero_width_mean", "zero_width_std", "z_width", "ratio_width",
    "zero_d_f3_mean", "zero_d_f3_std", "z_d_f3", "ratio_d_f3",
    "zero_d_f5_mean", "zero_d_f5_std", "z_d_f5", "ratio_d_f5",
    "zero_mmd2_mean", "zero_mmd2_std", "z_mmd2", "ratio_mmd2",
]


def load(path: Path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dump(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    payload = load(JSON_PATH)
    params_a = load(PARAMS_A)

    rows_used = [int(s["rows_used"]) for s in params_a.get("computation", {}).get("shards", [])]
    n_used_a = sum(rows_used)
    cut = payload.setdefault("params_cut_a", {})
    cut["cut_n_used"] = n_used_a
    cut["cut_n_used_note"] = (
        "sum of computation.shards[*].rows_used in cache_h5/b0_gauss_params_cut_a.json; "
        "the cached params file's cut.n_used is 0 because compute_params does not fill it"
    )
    cut["n_train_rows_cut_a"] = n_used_a
    dump(JSON_PATH, payload)

    cells = payload.get("cut_a_40cell_table", [])
    zero_map = {}
    for entry in (payload.get("zero_reference_cut_a", {}).get("bootstrap", {}) or {}).get("per_cell", []):
        zero_map[int(entry["cell"])] = entry

    rows = []
    for entry in cells:
        cell = int(entry["cell"])
        z = zero_map.get(cell, {})
        row = {
            "cell": cell,
            "label": entry.get("label"),
            "eta_bin": entry.get("eta_bin"),
            "pt_bin": entry.get("pt_bin"),
            "q": entry.get("q"),
            "N_truth": entry.get("N_truth"),
            "N_model": entry.get("N_model"),
            "truth_med": (entry.get("truth") or {}).get("med"),
            "truth_sigma68": (entry.get("truth") or {}).get("sigma68"),
            "model_med": (entry.get("model") or {}).get("med"),
            "model_sigma68": (entry.get("model") or {}).get("sigma68"),
            "offset": entry.get("offset"),
            "width": entry.get("width"),
            "d_f3": entry.get("d_f3"),
            "d_f5": entry.get("d_f5"),
            "ks_r_k": ((entry.get("ks") or {}).get("r_k") or {}).get("statistic"),
            "ks_d_eta": ((entry.get("ks") or {}).get("d_eta") or {}).get("statistic"),
            "ks_d_phi": ((entry.get("ks") or {}).get("d_phi") or {}).get("statistic"),
            "mmd2": entry.get("mmd2"),
        }
        for key in ("offset", "width", "d_f3", "d_f5", "mmd2"):
            zm = (z.get(key) or {})
            row["zero_%s_mean" % key] = zm.get("mean")
            row["zero_%s_std" % key] = zm.get("std")
            val = row.get(key)
            mean, std = zm.get("mean"), zm.get("std")
            if isinstance(val, (int, float)):
                row["z_%s" % key] = ((val - mean) / std) if (mean is not None and std) else None
                row["ratio_%s" % key] = (val / mean) if mean not in (None, 0.0) else None
            else:
                row["z_%s" % key] = None
                row["ratio_%s" % key] = None
        rows.append(row)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print("wrote %s (%d rows)" % (CSV_PATH, len(rows)))
    print("patched params_cut_a.cut_n_used = %d" % n_used_a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
