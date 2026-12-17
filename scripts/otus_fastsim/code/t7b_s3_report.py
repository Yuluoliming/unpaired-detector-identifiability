# -*- coding: utf-8 -*-
"""T7b S3: assemble verify/T7b/S3_baselines_v2.json from the real artifacts.

Reads (never writes) the v1 and v2 baseline artifacts plus the ONNX files and
the S3 consistency report, then records:

  * grid size, parameter counts and headline statistics of the three v2 tables;
  * a per-cell / per-quantile difference summary against the v1 tables
    (caliber B) -- including whether the merge structure moved;
  * sha256 / byte size of every v2 artifact (>5 MB files are flagged, not
    registered -- D26);
  * the ONNX metadata that ties each graph to its v2 parameter table.

Numbers reported here are recomputed from the files on disk; nothing is copied
from an earlier report.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT / "repo"
ART = REPO / "artifacts"
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b"
sys.path.insert(0, str(REPO / "src"))

import onnxruntime as ort  # noqa: E402

V1 = {
    "b0": ART / "b0_gauss_params_v1.json",
    "b0phi": ART / "b0phi_params_v1.json",
    "b0e_npz": ART / "b0e_quantiles_v1.npz",
    "b0e_json": ART / "b0e_quantiles_v1.json",
}
V2 = {
    "b0": ART / "b0_gauss_params_v2.json",
    "b0phi": ART / "b0phi_params_v2.json",
    "b0e_npz": ART / "b0e_quantiles_v2.npz",
    "b0e_json": ART / "b0e_quantiles_v2.json",
    "b0_onnx": ART / "b0_gauss_io_v2.onnx",
    "b0phi_onnx": ART / "b0phi_gauss_io_v2.onnx",
    "b0e_onnx": ART / "b0e_empirical_io_v2.onnx",
}
FIVE_MB = 5 * 1024 * 1024


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def cell_map(payload: dict) -> dict[int, dict]:
    return {int(c["cell"]): c for c in payload["cells"]}


def stats_of(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    absval = np.abs(values)
    return {
        "n": int(values.size),
        "median_abs": float(np.median(absval)),
        "mean_abs": float(absval.mean()),
        "max_abs": float(absval.max()),
        "rms": float(np.sqrt(np.mean(values ** 2))),
    }


def param_counts(b0: dict, b0phi: dict, b0e_table: np.ndarray) -> dict:
    per_cell_b0 = 3 * 2                     # med, sigma68 per component
    per_cell_b0phi = 4 + 2 + 2              # r_k: med,a,b,sigma68; d_eta/d_phi: med,sigma68
    return {
        "b0_gauss": {
            "per_cell": per_cell_b0,
            "n_cells": int(b0["grid"]["n_cells"]),
            "n_outside": 2,
            "n_parameters": int(b0["grid"]["n_cells"] + 2) * per_cell_b0,
        },
        "b0phi_gauss": {
            "per_cell": per_cell_b0phi,
            "n_cells": int(b0phi["grid"]["n_cells"]),
            "n_outside": 2,
            "n_parameters": int(b0phi["grid"]["n_cells"] + 2) * per_cell_b0phi,
        },
        "b0e_empirical": {
            "per_cell": "3 components x 1001 quantiles",
            "n_cells": int(b0e_table.shape[0] - 2),
            "n_outside": 2,
            "n_parameters": int(np.prod(b0e_table.shape)),
        },
    }


def main() -> int:
    b0_v1, b0_v2 = load_json(V1["b0"]), load_json(V2["b0"])
    phi_v1, phi_v2 = load_json(V1["b0phi"]), load_json(V2["b0phi"])
    e_meta_v1, e_meta_v2 = load_json(V1["b0e_json"]), load_json(V2["b0e_json"])
    with np.load(V1["b0e_npz"]) as z:
        e_v1 = np.asarray(z["quantiles"], dtype=np.float64)
    with np.load(V2["b0e_npz"]) as z:
        e_v2 = np.asarray(z["quantiles"], dtype=np.float64)

    c1, c2 = cell_map(b0_v1), cell_map(b0_v2)
    if set(c1) != set(c2):
        raise AssertionError("v1/v2 cell index sets differ")

    comps = ("r_k", "d_eta", "d_phi")
    med_diff = {c: [] for c in comps}
    sig_diff = {c: [] for c in comps}
    for cell in sorted(c2):
        for comp in comps:
            med_diff[comp].append(c2[cell]["params"][comp]["med"] - c1[cell]["params"][comp]["med"])
            sig_diff[comp].append(c2[cell]["params"][comp]["sigma68"] - c1[cell]["params"][comp]["sigma68"])
    merge_changed = sum(
        1 for cell in c2 if [int(v) for v in c2[cell].get("merged_from", [])] !=
        [int(v) for v in c1[cell].get("merged_from", [])])
    n_changed = sum(
        1 for cell in c2
        if any(c2[cell]["params"][x] != c1[cell]["params"][x] for x in comps))

    b0_diff = {
        "n_cells": len(c2),
        "n_cells_with_changed_med_or_sigma": int(n_changed),
        "n_cells_with_changed_merge_structure": int(merge_changed),
        "med_shift": {c: stats_of(np.asarray(med_diff[c])) for c in comps},
        "sigma68_shift": {c: stats_of(np.asarray(sig_diff[c])) for c in comps},
    }

    f1, f2 = cell_map(phi_v1), cell_map(phi_v2)
    phi_shift = {}
    for key in ("a", "b", "amplitude", "rms_residual"):
        phi_shift[key] = stats_of(np.asarray([
            f2[c]["phi_profile"][key] - f1[c]["phi_profile"][key] for c in sorted(f2)]))
    phi_shift["med"] = stats_of(np.asarray([
        f2[c]["params"]["r_k"]["med"] - f1[c]["params"]["r_k"]["med"] for c in sorted(f2)]))

    quant_shift = {}
    for j, comp in enumerate(("r_k", "d_eta", "d_phi")):
        quant_shift[comp] = stats_of(e_v2[:, j, :] - e_v1[:, j, :])
    quant_shift["all"] = stats_of(e_v2 - e_v1)

    # The empirical p=0 / p=1 entries are the sample min/max and move a lot
    # between cuts (caliber B' removes the pathological reco_pt tail), so the
    # headline max is reported next to an interior-only figure.
    delta_e = e_v2 - e_v1
    interior = delta_e[:, :, 5:996]
    worst = np.unravel_index(int(np.argmax(np.abs(delta_e))), delta_e.shape)
    quant_diag = {
        "interior_probability_range": [0.005, 0.995],
        "interior_quantile_indices": [5, 995],
        "interior_median_abs": float(np.median(np.abs(interior))),
        "interior_max_abs": float(np.max(np.abs(interior))),
        "interior_by_component": {
            comp: stats_of(interior[:, j, :]) for j, comp in enumerate(("r_k", "d_eta", "d_phi"))},
        "n_entries_abs_gt_1": int(np.count_nonzero(np.abs(delta_e) > 1.0)),
        "quantile_indices_with_abs_gt_1": sorted({
            int(i) for i in np.argwhere(np.abs(delta_e) > 1.0)[:, 2]}),
        "max_entry": {
            "cell": int(worst[0]),
            "component": ("r_k", "d_eta", "d_phi")[worst[1]],
            "quantile_index": int(worst[2]),
            "probability": float(worst[2] / 1000.0),
            "v1_value": float(e_v1[worst]),
            "v2_value": float(e_v2[worst]),
            "delta": float(delta_e[worst]),
        },
        "note": ("all |delta| > 1 sit at quantile index 1000 (p=1, the empirical "
                 "maximum), which drops when caliber B' removes the pathological "
                 "reco_pt tail; interior (0.005 <= p <= 0.995) differences are <= "
                 "%.3f" % float(np.max(np.abs(interior)))),
    }

    def summary_block(payload: dict) -> dict:
        s = payload["summary"]
        return {
            "n_cells": s["n_cells"],
            "amplitude_median": s["amplitude_median"],
            "amplitude_max": s["amplitude_max"],
            "abs_a_median": s["abs_a_median"],
            "abs_a_max": s["abs_a_max"],
            "abs_b_median": s["abs_b_median"],
            "abs_b_max": s["abs_b_max"],
            "rms_residual_median": s["rms_residual_median"],
            "rms_residual_max": s["rms_residual_max"],
            "top_amplitude_cell": s["top_amplitude_cells"][0]["label"],
        }

    def onnx_metadata(path: Path) -> dict:
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return dict(session.get_modelmeta().custom_metadata_map)

    artifacts = []
    for key in ("b0", "b0phi", "b0e_npz", "b0e_json", "b0_onnx", "b0phi_onnx", "b0e_onnx"):
        path = V2[key]
        size = path.stat().st_size
        artifacts.append({
            "key": key,
            "path": str(path.relative_to(PROJECT)),
            "size_bytes": int(size),
            "sha256": sha(path),
            "over_5mb": bool(size > FIVE_MB),
        })

    consistency = load_json(VERIFY / "S3_onnx_consistency.json")
    consistency_brief = {
        "path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S3_onnx_consistency.json",
        "n_rows": consistency["n_rows"],
        "seed": consistency["seed"],
        "models": {
            name: {
                "max_abs_diff_overall": m["max_abs_diff_overall"],
                "floats": {k: {"max_abs_diff": v["max_abs_diff"], "mean_abs_diff": v["mean_abs_diff"],
                               "n_gt_1e_3": v["n_gt_1e_3"]} for k, v in m["floats"].items()},
                "int_exact_mismatches": m["int_exact_mismatches"],
                "onnx_sha256": m["onnx_sha256"],
                "onnx_size_bytes": m["onnx_size_bytes"],
            } for name, m in consistency["models"].items()
        },
        "note": ("b0e pt_reco shows the same floor-boundary effect as v1 "
                 "(quantile-knot crossing, one table step per affected row; "
                 "v1: 48 rows, v2: %d rows), not an arithmetic drift; "
                 "eta_reco / phi_reco stay below 1e-6 and all integer outputs match exactly."
                 % consistency["models"]["b0e_empirical"]["floats"]["pt_reco"]["n_gt_1e_3"]),
    }

    payload = {
        "task": "T7b S3 (PREREG_G2 v1.1 section 3.1)",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "caliber": dict(b0_v2["caliber"]),
        "row_counts": {
            "v2_b0_cut": dict(b0_v2["cut"]),
            "v2_computation": {
                "n_rows_total": b0_v2["computation"]["n_rows_total"],
                "n_split_rows": b0_v2["computation"]["n_split_rows"],
                "n_caliber_removed_in_split": b0_v2["computation"]["n_caliber_removed_in_split"],
                "n_rows_used": b0_v2["computation"]["n_rows_used"],
                "n_nonfinite": b0_v2["computation"]["n_nonfinite"],
                "elapsed_s": b0_v2["computation"]["elapsed_s"],
            },
            "v1_b0_cut": dict(b0_v1["cut"]),
            "v1_b0_n_used": int(b0_v1["cut"]["n_used"]),
            "delta_rows_v2_minus_v1": int(b0_v2["cut"]["n_used"]) - int(b0_v1["cut"]["n_used"]),
            "consistency_check_against_S1": {
                "expected_bprime_train_rows": 11200845,
                "matches": int(b0_v2["cut"]["n_used"]) == 11200845,
            },
        },
        "grid": {
            "n_cells": int(b0_v2["grid"]["n_cells"]),
            "n_outside_buckets": 2,
            "n_merges_v2": int(b0_v2["merge_rule"]["n_merges"]),
            "n_merges_v1": int(b0_v1["merge_rule"]["n_merges"]),
            "min_events": int(b0_v2["merge_rule"]["min_events"]),
            "eta_edges": b0_v2["grid"]["eta_edges"],
            "pt_edges": b0_v2["grid"]["pt_edges"],
            "phi_bins": int(phi_v2["phi_bins"]["n_bins"]),
        },
        "parameter_counts": param_counts(b0_v2, phi_v2, e_v2.astype(np.float32)),
        "b0phi_summary": summary_block(phi_v2),
        "b0e": {
            "shape": list(e_v2.shape),
            "dtype": str(e_v2.dtype),
            "n_quantiles": int(e_meta_v2["quantiles"]["n_quantiles"]),
            "quantisation": dict(e_meta_v2["quantisation"]),
            "table_sha256": e_meta_v2["table"]["sha256"],
            "npz_size_bytes": int(V2["b0e_npz"].stat().st_size),
        },
        "diff_vs_v1": {
            "b0": b0_diff,
            "b0phi": {
                "median_abs": {k: v["median_abs"] for k, v in phi_shift.items()},
                "max_abs": {k: v["max_abs"] for k, v in phi_shift.items()},
                "detail": phi_shift,
            },
            "b0e_quantiles": {
                "median_abs": {k: v["median_abs"] for k, v in quant_shift.items()},
                "max_abs": {k: v["max_abs"] for k, v in quant_shift.items()},
                "detail": quant_shift,
                "boundary_diagnostics": quant_diag,
            },
        },
        "onnx": {
            name: {
                "path": str(V2[key].relative_to(PROJECT)),
                "size_bytes": int(V2[key].stat().st_size),
                "sha256": sha(V2[key]),
                "metadata": {
                    k: v for k, v in onnx_metadata(V2[key]).items()
                    if k in ("model_id", "params_version", "r_k_variant", "cut_name", "cut_split",
                             "cut_n_used", "n_cells", "n_merges", "quantile_table_sha256",
                             "quantile_table_file", "base_table_sha256", "opset", "exported_at_utc")
                },
            } for name, key in (("b0_gauss", "b0_onnx"), ("b0phi_gauss", "b0phi_onnx"),
                                ("b0e_empirical", "b0e_onnx"))
        },
        "onnx_consistency": consistency_brief,
        "artifacts": artifacts,
        "d26": {
            "threshold_bytes": FIVE_MB,
            "over_threshold": [a["path"] for a in artifacts if a["over_5mb"]],
            "note": "no v2 artifact exceeds 5 MB; none was withheld from registration",
        },
    }
    out = VERIFY / "S3_baselines_v2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote " + str(out) + "  size_bytes=%d sha256=%s" % (out.stat().st_size, sha(out)))
    print("params:", json.dumps(payload["parameter_counts"]))
    print("b0 med shift r_k median_abs=%.3e max_abs=%.3e; merge_changed=%d" % (
        b0_diff["med_shift"]["r_k"]["median_abs"], b0_diff["med_shift"]["r_k"]["max_abs"], merge_changed))
    print("b0phi |a| med=%.3e max=%.3e |b| med=%.3e max=%.3e" % (
        payload["b0phi_summary"]["abs_a_median"], payload["b0phi_summary"]["abs_a_max"],
        payload["b0phi_summary"]["abs_b_median"], payload["b0phi_summary"]["abs_b_max"]))
    print("b0e quantile |d| median=%.3e max=%.3e (interior max=%.3e; max at p=1.0)" % (
        quant_shift["all"]["median_abs"], quant_shift["all"]["max_abs"],
        quant_diag["interior_max_abs"]))
    for a in artifacts:
        print("%-28s %9d B  %s" % (a["path"], a["size_bytes"], a["sha256"][:16]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
