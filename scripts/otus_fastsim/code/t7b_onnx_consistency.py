"""T7b S3: torch vs onnxruntime (CPU) consistency for the v2 baselines.

Same protocol as code/t7a_onnx_consistency.py: 200,000 rows, seed 20261106,
q in {-1, +1}, pt log-uniform in [3.5, 200), eta uniform in [-2.4, 2.4),
phi uniform in [-pi, pi), z ~ N(0, 1).  Both torch and onnxruntime receive the
identical float32 tensors.  Reported per output: max |diff|, mean |diff|, number
and fraction of rows with |diff| > 1e-3.  Integer outputs (q_reco, flags) are
compared exactly.

Models are the explicitly loaded v2 artifacts (b0_gauss_v2 / b0phi_v2 / b0e_v2)
paired with b0_gauss_io_v2.onnx / b0phi_gauss_io_v2.onnx /
b0e_empirical_io_v2.onnx; the v1 default paths are not used.

Output: verify/T7b/S3_onnx_consistency.json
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
sys.path.insert(0, str(REPO / "src"))

from otus_fastsim.export import INPUT_NAMES, OUTPUT_NAMES  # noqa: E402
from otus_fastsim.models.b0_gauss import B0Gauss  # noqa: E402
from otus_fastsim.models.b0e_empirical import B0eEmpirical  # noqa: E402
from otus_fastsim.models.b0phi_gauss import B0phiGauss  # noqa: E402

SEED = 20261106
N_ROWS = 200_000
CHUNK = 50_000
FLOAT_OUTPUTS = ("pt_reco", "eta_reco", "phi_reco")
INT_OUTPUTS = ("q_reco", "flags")
ARTIFACTS = REPO / "artifacts"


def make_inputs(n_rows: int, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pt = np.exp(rng.uniform(np.log(3.5), np.log(199.999999), n_rows)).astype(np.float32)
    eta = rng.uniform(-2.4, 2.4, n_rows).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, n_rows).astype(np.float32)
    q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_rows)
    z = rng.standard_normal((n_rows, 3)).astype(np.float32)
    return {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z}


def load_model(name: str):
    if name == "b0_gauss":
        return (B0Gauss.from_params_json(ARTIFACTS / "b0_gauss_params_v2.json"),
                ARTIFACTS / "b0_gauss_io_v2.onnx")
    if name == "b0phi_gauss":
        return (B0phiGauss.from_params_json(ARTIFACTS / "b0phi_params_v2.json"),
                ARTIFACTS / "b0phi_gauss_io_v2.onnx")
    if name == "b0e_empirical":
        return (B0eEmpirical.from_artifacts(ARTIFACTS / "b0e_quantiles_v2.npz",
                                            ARTIFACTS / "b0e_quantiles_v2.json"),
                ARTIFACTS / "b0e_empirical_io_v2.onnx")
    raise ValueError(name)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def run_model(name: str, inputs: dict[str, np.ndarray]) -> dict:
    model, onnx_path = load_model(name)
    if not onnx_path.is_file():
        raise FileNotFoundError(onnx_path)
    if str(getattr(model, "params_version", "")) != "v2":
        raise AssertionError("%s: params_version=%r != v2" % (name, getattr(model, "params_version", None)))
    model.eval()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    n_rows = int(inputs["pt"].shape[0])
    stats = {key: {"max_abs_diff": 0.0, "mean_abs_diff": 0.0, "n_gt_1e_3": 0,
                   "frac_gt_1e_3": 0.0, "sum_abs_diff": 0.0} for key in FLOAT_OUTPUTS}
    int_mismatch = {key: 0 for key in INT_OUTPUTS}
    start = time.perf_counter()
    with torch.no_grad():
        for begin in range(0, n_rows, CHUNK):
            end = min(begin + CHUNK, n_rows)
            chunk = {key: value[begin:end] for key, value in inputs.items()}
            tensor_args = (
                torch.from_numpy(chunk["q"]),
                torch.from_numpy(chunk["pt"]),
                torch.from_numpy(chunk["eta"]),
                torch.from_numpy(chunk["phi"]),
                torch.from_numpy(chunk["z"]),
            )
            torch_outputs = model(*tensor_args)
            ort_outputs = session.run(list(OUTPUT_NAMES), {key: chunk[key] for key in INPUT_NAMES})
            for key, ort_value in zip(OUTPUT_NAMES, ort_outputs):
                torch_value = torch_outputs[key].numpy()
                if key in FLOAT_OUTPUTS:
                    diff = np.abs(torch_value.astype(np.float64) - ort_value.astype(np.float64))
                    entry = stats[key]
                    entry["max_abs_diff"] = max(entry["max_abs_diff"], float(diff.max()))
                    entry["sum_abs_diff"] += float(diff.sum())
                    entry["n_gt_1e_3"] += int((diff > 1e-3).sum())
                else:
                    if not np.array_equal(torch_value, ort_value):
                        int_mismatch[key] += int((torch_value != ort_value).sum())
    elapsed = time.perf_counter() - start
    for key in FLOAT_OUTPUTS:
        entry = stats[key]
        entry["mean_abs_diff"] = entry.pop("sum_abs_diff") / n_rows
        entry["frac_gt_1e_3"] = entry["n_gt_1e_3"] / n_rows
        entry["max_abs_diff"] = float(entry["max_abs_diff"])
    return {
        "model_id": getattr(model, "model_id", name),
        "params_version": str(getattr(model, "params_version", "")),
        "cut_name": str(model.cut.get("name", "")),
        "onnx_path": str(onnx_path.relative_to(PROJECT)),
        "onnx_size_bytes": onnx_path.stat().st_size,
        "onnx_sha256": sha256_file(onnx_path),
        "floats": stats,
        "int_exact_mismatches": int_mismatch,
        "max_abs_diff_overall": float(max(stats[key]["max_abs_diff"] for key in FLOAT_OUTPUTS)),
        "elapsed_s": round(elapsed, 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="b0_gauss,b0phi_gauss,b0e_empirical",
                        help="comma separated subset of b0_gauss,b0phi_gauss,b0e_empirical")
    parser.add_argument("--rows", type=int, default=N_ROWS)
    parser.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S3_onnx_consistency.json")
    args = parser.parse_args(argv)

    inputs = make_inputs(args.rows)
    results = {}
    missing = []
    for name in [item.strip() for item in args.models.split(",") if item.strip()]:
        try:
            results[name] = run_model(name, inputs)
            print("[onnx] %s: max=%.6e (%s)" % (
                name, results[name]["max_abs_diff_overall"],
                ", ".join("%s=%.3e" % (key, results[name]["floats"][key]["max_abs_diff"])
                          for key in FLOAT_OUTPUTS)), flush=True)
        except FileNotFoundError as exc:
            missing.append(str(exc))
            print("[onnx] skip %s: %s" % (name, exc), flush=True)

    payload = {
        "date": "2026-11-07",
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
        "tolerance_note": "torch vs ORT float32 arithmetic is not bitwise identical; diffs above 1e-3 are counted separately per output",
        "models": results,
        "missing_onnx": missing,
    }
    out = PROJECT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
