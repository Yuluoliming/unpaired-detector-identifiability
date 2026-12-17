# -*- coding: utf-8 -*-
"""T7b S4: verify the B5 v2 checkpoint and its ONNX export, then merge the
consistency block into verify/T7b/S4_b5_training.json.

Checks
------
1. Checkpoint: keys, params_version, train_info.best_epoch, the MLP weight
   norm and the b0e table hash recorded in the payload.
2. torch vs onnxruntime (CPU) on the S3 protocol: 200,000 rows, seed
   20261106, q in {-1, +1}, pt log-uniform in [3.5, 200), eta uniform in
   [-2.4, 2.4), phi uniform in [-pi, pi), z ~ N(0, 1) -- the exact make_inputs
   of code/t7b_onnx_consistency.py is imported so the rows are identical.
3. Identity evidence for B5 == B0e v2 when the trained MLP stays at its
   zero-initialisation: max |delta_r| over the 200,000 rows, plus bitwise
   comparison of torch outputs and ONNX outputs between B5 and B0e.

Output: verify/T7b/S4_b5_training.json (consistency + identity_checks added).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT / "repo"
ARTIFACTS = REPO / "artifacts"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")))

from otus_fastsim.export import INPUT_NAMES, OUTPUT_NAMES  # noqa: E402
from otus_fastsim.models.b0e_empirical import B0eEmpirical  # noqa: E402
from otus_fastsim.models.b5_refine import B5Refine  # noqa: E402

from t7b_onnx_consistency import SEED, N_ROWS, CHUNK, FLOAT_OUTPUTS, INT_OUTPUTS, make_inputs  # noqa: E402

WEIGHTS = ARTIFACTS / "b5_refine_v2.pt"
ONNX = ARTIFACTS / "b5_refine_io_v2.onnx"
B0E_TABLE = ARTIFACTS / "b0e_quantiles_v2.npz"
B0E_METADATA = ARTIFACTS / "b0e_quantiles_v2.json"
B0E_ONNX = ARTIFACTS / "b0e_empirical_io_v2.onnx"
TRAIN_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "S4_b5_training.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _empty_stats() -> dict:
    return {key: {"max_abs_diff": 0.0, "mean_abs_diff": 0.0, "n_gt_1e_3": 0,
                  "frac_gt_1e_3": 0.0, "sum_abs_diff": 0.0} for key in FLOAT_OUTPUTS}


def _finalise(stats: dict, n_rows: int) -> dict:
    for key in FLOAT_OUTPUTS:
        entry = stats[key]
        entry["mean_abs_diff"] = entry.pop("sum_abs_diff") / n_rows
        entry["frac_gt_1e_3"] = entry["n_gt_1e_3"] / n_rows
        entry["max_abs_diff"] = float(entry["max_abs_diff"])
    return stats


def run_pair(model, onnx_path: Path, inputs: dict[str, np.ndarray]) -> dict:
    """torch vs ORT CPU on identical float32 inputs (same protocol as S3)."""
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)
    model.eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    n_rows = int(inputs["pt"].shape[0])
    stats = _empty_stats()
    int_mismatch = {key: 0 for key in INT_OUTPUTS}
    start = time.perf_counter()
    with torch.no_grad():
        for begin in range(0, n_rows, CHUNK):
            end = min(begin + CHUNK, n_rows)
            chunk = {key: value[begin:end] for key, value in inputs.items()}
            torch_outputs = model(
                torch.from_numpy(chunk["q"]),
                torch.from_numpy(chunk["pt"]),
                torch.from_numpy(chunk["eta"]),
                torch.from_numpy(chunk["phi"]),
                torch.from_numpy(chunk["z"]),
            )
            ort_outputs = session.run(list(OUTPUT_NAMES), {key: chunk[key] for key in INPUT_NAMES})
            for key, ort_value in zip(OUTPUT_NAMES, ort_outputs):
                torch_value = torch_outputs[key].numpy()
                if key in FLOAT_OUTPUTS:
                    diff = np.abs(torch_value.astype(np.float64) - ort_value.astype(np.float64))
                    entry = stats[key]
                    entry["max_abs_diff"] = max(entry["max_abs_diff"], float(diff.max()))
                    entry["sum_abs_diff"] += float(diff.sum())
                    entry["n_gt_1e_3"] += int((diff > 1e-3).sum())
                elif not np.array_equal(torch_value, ort_value):
                    int_mismatch[key] += int((torch_value != ort_value).sum())
    elapsed = time.perf_counter() - start
    stats = _finalise(stats, n_rows)
    cut = getattr(model, "cut", None)
    if cut is None and hasattr(model, "base"):
        cut = model.base.cut
    return {
        "model_id": getattr(model, "model_id", "b5_refine"),
        "params_version": str(getattr(model, "params_version", "")),
        "cut_name": str((cut or {}).get("name", "")),
        "onnx_path": str(onnx_path.relative_to(PROJECT)),
        "onnx_size_bytes": int(onnx_path.stat().st_size),
        "onnx_sha256": sha256_file(onnx_path),
        "floats": stats,
        "int_exact_mismatches": int_mismatch,
        "max_abs_diff_overall": float(max(stats[key]["max_abs_diff"] for key in FLOAT_OUTPUTS)),
        "elapsed_s": round(elapsed, 2),
    }


def run_onnx_only(onnx_path: Path, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    n_rows = int(inputs["pt"].shape[0])
    outputs = {key: [] for key in OUTPUT_NAMES}
    for begin in range(0, n_rows, CHUNK):
        end = min(begin + CHUNK, n_rows)
        chunk = {key: value[begin:end] for key, value in inputs.items()}
        values = session.run(list(OUTPUT_NAMES), {key: chunk[key] for key in INPUT_NAMES})
        for key, value in zip(OUTPUT_NAMES, values):
            outputs[key].append(value)
    return {key: np.concatenate(parts, axis=0) for key, parts in outputs.items()}


def compare_outputs(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict:
    floats: dict[str, dict] = {}
    int_mismatch: dict[str, int] = {}
    for key in FLOAT_OUTPUTS:
        diff = np.abs(a[key].astype(np.float64) - b[key].astype(np.float64))
        floats[key] = {
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
            "n_gt_1e_3": int((diff > 1e-3).sum()),
            "frac_gt_1e_3": float((diff > 1e-3).mean()),
            "n_bitwise_different": int((a[key] != b[key]).sum()),
        }
    for key in INT_OUTPUTS:
        int_mismatch[key] = int((a[key] != b[key]).sum()) if a[key].shape == b[key].shape else -1
    return {
        "floats": floats,
        "int_mismatches": int_mismatch,
        "bitwise_identical_overall": bool(
            all(v["n_bitwise_different"] == 0 for v in floats.values())
            and all(v == 0 for v in int_mismatch.values())
        ),
    }


def torch_outputs(model, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    outputs = {key: [] for key in OUTPUT_NAMES}
    with torch.no_grad():
        for begin in range(0, int(inputs["pt"].shape[0]), CHUNK):
            end = min(begin + CHUNK, int(inputs["pt"].shape[0]))
            chunk = {key: value[begin:end] for key, value in inputs.items()}
            result = model(
                torch.from_numpy(chunk["q"]),
                torch.from_numpy(chunk["pt"]),
                torch.from_numpy(chunk["eta"]),
                torch.from_numpy(chunk["phi"]),
                torch.from_numpy(chunk["z"]),
            )
            for key in OUTPUT_NAMES:
                outputs[key].append(result[key].numpy())
    return {key: np.concatenate(parts, axis=0) for key, parts in outputs.items()}


def delta_stats(model, inputs: dict[str, np.ndarray]) -> dict:
    """max |dr| per component and overall over the consistency rows."""
    max_abs = np.zeros(3, dtype=np.float64)
    sum_abs = np.zeros(3, dtype=np.float64)
    n_nonzero = 0
    n_entries = 0
    per_row_max = []
    with torch.no_grad():
        for begin in range(0, int(inputs["pt"].shape[0]), CHUNK):
            end = min(begin + CHUNK, int(inputs["pt"].shape[0]))
            chunk = {key: value[begin:end] for key, value in inputs.items()}
            q = torch.from_numpy(chunk["q"])
            pt = torch.from_numpy(chunk["pt"])
            eta = torch.from_numpy(chunk["eta"])
            phi = torch.from_numpy(chunk["phi"])
            z = torch.from_numpy(chunk["z"])
            residuals, _index = model.base.sample_residuals(q, pt, eta, phi, z)
            condition = model.condition(q, pt, eta, phi)
            delta = model.delta_r(residuals, condition).numpy().astype(np.float64)
            max_abs = np.maximum(max_abs, np.abs(delta).max(axis=0))
            sum_abs += np.abs(delta).sum(axis=0)
            n_nonzero += int((delta != 0.0).sum())
            n_entries += int(delta.size)
            per_row_max.append(np.abs(delta).max(axis=1))
    per_row = np.concatenate(per_row_max, axis=0)
    return {
        "components": ["r_k", "d_eta", "d_phi"],
        "max_abs_per_component": [float(v) for v in max_abs],
        "mean_abs_per_component": [float(v / max(n_entries // 3, 1)) for v in sum_abs],
        "max_abs_overall": float(max_abs.max()),
        "mean_abs_overall": float(sum_abs.sum() / max(n_entries, 1)),
        "n_entries": int(n_entries),
        "n_nonzero": int(n_nonzero),
        "fraction_nonzero": float(n_nonzero / max(n_entries, 1)),
        "max_abs_per_row": float(per_row.max()),
        "n_rows": int(per_row.size),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=N_ROWS)
    parser.add_argument("--json", default=str(TRAIN_JSON))
    args = parser.parse_args(argv)

    json_path = Path(args.json)
    if not json_path.is_file():
        raise FileNotFoundError(json_path)
    for path in (WEIGHTS, ONNX, B0E_TABLE, B0E_METADATA, B0E_ONNX):
        if not path.is_file():
            raise FileNotFoundError(path)

    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=False)
    if checkpoint.get("params_version") != "v2":
        raise AssertionError("checkpoint params_version=%r != v2" % (checkpoint.get("params_version"),))
    table_sha = sha256_file(B0E_TABLE)
    if checkpoint.get("b0e_table_sha256") != table_sha:
        raise AssertionError("checkpoint b0e_table_sha256 != %s" % table_sha)
    mlp_state = checkpoint["mlp_state_dict"]
    weight_abs_sum = float(sum(float(v.abs().sum()) for v in mlp_state.values()))
    weight_max_abs = float(max(float(v.abs().max()) for v in mlp_state.values()))
    layer_ids = sorted({int(key.split(".")[0]) for key in mlp_state if key.split(".")[0].isdigit()})
    final_layer = str(layer_ids[-1]) if layer_ids else ""
    final_weight_max = float(mlp_state[final_layer + ".weight"].abs().max()) if final_layer else float("nan")
    final_bias_key = final_layer + ".bias"
    final_bias_max = float(mlp_state[final_bias_key].abs().max()) if final_bias_key in mlp_state else float("nan")
    last_layer_zero = bool(final_weight_max == 0.0 and (final_bias_max == 0.0 or final_bias_key not in mlp_state))
    train_info = checkpoint.get("train_info", {})

    model = B5Refine.from_artifacts(WEIGHTS, B0E_TABLE, B0E_METADATA)
    if model.params_version != "v2":
        raise AssertionError("loaded model params_version=%r != v2" % (model.params_version,))
    model.eval()
    base = model.base

    inputs = make_inputs(args.rows)
    print("[b5-v2-verify] inputs: %d rows, seed %d" % (args.rows, SEED), flush=True)

    b5 = run_pair(model, ONNX, inputs)
    print("[b5-v2-verify] torch vs ORT: max=%.6e (pt=%.3e eta=%.3e phi=%.3e), int mismatch=%s" % (
        b5["max_abs_diff_overall"], b5["floats"]["pt_reco"]["max_abs_diff"],
        b5["floats"]["eta_reco"]["max_abs_diff"], b5["floats"]["phi_reco"]["max_abs_diff"],
        b5["int_exact_mismatches"]), flush=True)

    b5_torch = torch_outputs(model, inputs)
    b0e_torch = torch_outputs(base, inputs)
    torch_compare = compare_outputs(b5_torch, b0e_torch)
    print("[b5-v2-verify] B5 vs B0e (torch): bitwise=%s max=%.3e" % (
        torch_compare["bitwise_identical_overall"],
        max(v["max_abs_diff"] for v in torch_compare["floats"].values())), flush=True)

    b5_onnx = run_onnx_only(ONNX, inputs)
    b0e_onnx = run_onnx_only(B0E_ONNX, inputs)
    onnx_compare = compare_outputs(b5_onnx, b0e_onnx)
    print("[b5-v2-verify] B5 onnx vs B0e onnx: bitwise=%s max=%.3e" % (
        onnx_compare["bitwise_identical_overall"],
        max(v["max_abs_diff"] for v in onnx_compare["floats"].values())), flush=True)

    deltas = delta_stats(model, inputs)
    print("[b5-v2-verify] delta_r: max|dr|=%.3e nonzero=%d/%d" % (
        deltas["max_abs_overall"], deltas["n_nonzero"], deltas["n_entries"]), flush=True)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    artifacts = payload.setdefault("artifacts", {})
    for key, path in (("weights", WEIGHTS), ("onnx", ONNX)):
        entry = artifacts.setdefault(key, {})
        entry["path"] = str(path)
        entry["size_bytes"] = int(path.stat().st_size)
        entry["sha256"] = sha256_file(path)
        entry["verified_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    is_identical = (
        last_layer_zero
        and deltas["max_abs_overall"] == 0.0
        and torch_compare["bitwise_identical_overall"]
        and onnx_compare["bitwise_identical_overall"]
    )
    payload["consistency"] = {
        "protocol": {
            "seed": SEED,
            "n_rows": int(args.rows),
            "input_generation": {
                "q": "uniform choice {-1, +1}",
                "pt": "log-uniform in [3.5, 200)",
                "eta": "uniform in [-2.4, 2.4)",
                "phi": "uniform in [-pi, pi)",
                "z": "standard normal [n, 3]",
            },
            "runtime": {
                "torch": torch.__version__,
                "onnxruntime": ort.__version__,
                "providers": ["CPUExecutionProvider"],
                "chunk_rows": CHUNK,
            },
            "input_source": "imported make_inputs from code/t7b_onnx_consistency.py (identical rows to S3)",
            "tolerance_note": "torch vs ORT float32 arithmetic is not bitwise identical; diffs above 1e-3 are counted separately per output",
        },
        "models": {"b5_refine": b5},
    }
    payload["identity_checks"] = {
        "is_b0e_identical": bool(is_identical),
        "criterion": "checkpoint MLP output layer (last Linear, weight and bias) exactly zero AND max|dr| == 0 over the 200k consistency rows AND B5 outputs bitwise equal to B0e v2 (torch and ONNX)",
        "checkpoint_best_epoch": train_info.get("best_epoch"),
        "checkpoint_epochs_run": train_info.get("epochs_run"),
        "checkpoint_params_version": checkpoint.get("params_version"),
        "checkpoint_format": checkpoint.get("format"),
        "checkpoint_mlp_weight_abs_sum": weight_abs_sum,
        "checkpoint_mlp_weight_max_abs": weight_max_abs,
        "checkpoint_mlp_final_layer": final_layer,
        "checkpoint_mlp_final_layer_weight_max_abs": final_weight_max,
        "checkpoint_mlp_final_layer_bias_max_abs": final_bias_max,
        "checkpoint_mlp_final_layer_zero": last_layer_zero,
        "checkpoint_b0e_table_sha256": checkpoint.get("b0e_table_sha256"),
        "b0e_table_sha256_recomputed": table_sha,
        "b0e_table_sha256_matches": bool(checkpoint.get("b0e_table_sha256") == table_sha),
        "delta_r": deltas,
        "b5_vs_b0e_torch": torch_compare,
        "b5_onnx_vs_b0e_onnx": onnx_compare,
        "verification_note": (
            "B5 == B0e v2 when the trained MLP never leaves its zero initialisation: "
            "dr = 0 exactly, so both the torch module and the ONNX graph reproduce the "
            "B0e v2 outputs.  On the identical 200k rows the b5_refine_io_v2.onnx and "
            "b0e_empirical_io_v2.onnx outputs are compared directly."
        ),
    }
    if is_identical:
        note = ("B5 v2 stayed at the zero-initialised MLP (best_epoch = -1): the trained model is identical to B0e v2, documented in identity_checks.")
        deviations = payload.setdefault("deviations", [])
        if note not in deviations:
            deviations.append(note)
    json_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote %s" % json_path)
    print("identity: is_b0e_identical=%s (weights_abs_sum=%.3e, max|dr|=%.3e, torch_bitwise=%s, onnx_bitwise=%s)" % (
        is_identical, weight_abs_sum, deltas["max_abs_overall"],
        torch_compare["bitwise_identical_overall"], onnx_compare["bitwise_identical_overall"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
