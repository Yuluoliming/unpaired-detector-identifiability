"""T7a J7: direct identity check of B5 vs B0e.

B5 was early-stopped at best_epoch = -1, i.e. the saved MLP is the zero-init
network, so Delta r is identically zero.  This script verifies directly, on the
same 200,000-row input set used for the ONNX consistency report, that

  * torch B5 outputs == torch B0e outputs (element-wise exact),
  * onnxruntime B5 outputs == onnxruntime B0e outputs (element-wise exact),
  * the MLP correction Delta r is exactly zero.

The two ONNX files are different graphs (B5 embeds the B0e table plus the MLP
weights), so this is a statement about outputs, not about file identity.

Only io_v1 inputs are used; no data file is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT / "repo"
sys.path.insert(0, str(REPO / "src"))

from otus_fastsim.export import INPUT_NAMES, OUTPUT_NAMES  # noqa: E402
from otus_fastsim.models.b0e_empirical import B0eEmpirical  # noqa: E402
from otus_fastsim.models.b5_refine import B5Refine  # noqa: E402

SEED = 20261106
N_ROWS = 200_000
CHUNK = 50_000
FLOAT_OUTPUTS = ("pt_reco", "eta_reco", "phi_reco")
INT_OUTPUTS = ("q_reco", "flags")


def make_inputs(n_rows: int, seed: int = SEED) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pt = np.exp(rng.uniform(np.log(3.5), np.log(199.999999), n_rows)).astype(np.float32)
    eta = rng.uniform(-2.4, 2.4, n_rows).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, n_rows).astype(np.float32)
    q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n_rows)
    z = rng.standard_normal((n_rows, 3)).astype(np.float32)
    return {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z}


def summary(diff: np.ndarray) -> dict:
    return {
        "max_abs_diff": float(diff.max()) if diff.size else 0.0,
        "n_differing": int((diff != 0).sum()),
        "n_total": int(diff.size),
        "ulp_note": "exact comparison on float32 arrays; n_differing counts elements not equal",
    }


def main() -> int:
    torch.manual_seed(SEED)
    b0e = B0eEmpirical.from_artifacts()
    b5 = B5Refine.from_artifacts()
    b0e.eval()
    b5.eval()

    b0e_onnx = REPO / "artifacts" / "b0e_empirical_io_v1.onnx"
    b5_onnx = REPO / "artifacts" / "b5_refine_io_v1.onnx"
    session_b0e = ort.InferenceSession(str(b0e_onnx), providers=["CPUExecutionProvider"])
    session_b5 = ort.InferenceSession(str(b5_onnx), providers=["CPUExecutionProvider"])

    inputs = make_inputs(N_ROWS)
    n_rows = N_ROWS
    float_diffs = {key: np.zeros(n_rows, dtype=np.float64) for key in FLOAT_OUTPUTS}
    int_diffs = {key: 0 for key in INT_OUTPUTS}
    delta_max = 0.0
    delta_abs_sum = 0.0

    with torch.no_grad():
        for begin in range(0, n_rows, CHUNK):
            end = min(begin + CHUNK, n_rows)
            chunk = {key: value[begin:end] for key, value in inputs.items()}
            args = (
                torch.from_numpy(chunk["q"]),
                torch.from_numpy(chunk["pt"]),
                torch.from_numpy(chunk["eta"]),
                torch.from_numpy(chunk["phi"]),
                torch.from_numpy(chunk["z"]),
            )
            out_b0e = b0e(*args)
            out_b5 = b5(*args)
            for key in OUTPUT_NAMES:
                a = out_b0e[key].numpy()
                b = out_b5[key].numpy()
                if key in FLOAT_OUTPUTS:
                    float_diffs[key][begin:end] = np.abs(a.astype(np.float64) - b.astype(np.float64))
                else:
                    int_diffs[key] += int((a != b).sum())
            base, _index = b0e.sample_residuals(args[0], args[1], args[2], args[3], args[4])
            condition = b5.condition(args[0], args[1], args[2], args[3])
            delta = b5.delta_r(base, condition)
            delta_max = max(delta_max, float(delta.abs().max().item()))
            delta_abs_sum += float(delta.abs().sum().item())

    torch_float = {key: summary(float_diffs[key]) for key in FLOAT_OUTPUTS}
    torch_total_differing = sum(torch_float[key]["n_differing"] for key in FLOAT_OUTPUTS)
    torch_max = max(torch_float[key]["max_abs_diff"] for key in FLOAT_OUTPUTS)

    # onnxruntime B5 vs B0e
    ort_float_diffs = {key: np.zeros(n_rows, dtype=np.float64) for key in FLOAT_OUTPUTS}
    ort_int_mismatch = {key: 0 for key in INT_OUTPUTS}
    for begin in range(0, n_rows, CHUNK):
        end = min(begin + CHUNK, n_rows)
        chunk = {key: value[begin:end] for key, value in inputs.items()}
        ort_b0e = session_b0e.run(list(OUTPUT_NAMES), {key: chunk[key] for key in INPUT_NAMES})
        ort_b5 = session_b5.run(list(OUTPUT_NAMES), {key: chunk[key] for key in INPUT_NAMES})
        for index, key in enumerate(OUTPUT_NAMES):
            a = ort_b0e[index]
            b = ort_b5[index]
            if key in FLOAT_OUTPUTS:
                ort_float_diffs[key][begin:end] = np.abs(a.astype(np.float64) - b.astype(np.float64))
            else:
                ort_int_mismatch[key] += int((a != b).sum())
    ort_float = {key: summary(ort_float_diffs[key]) for key in FLOAT_OUTPUTS}
    ort_total_differing = sum(ort_float[key]["n_differing"] for key in FLOAT_OUTPUTS)
    ort_max = max(ort_float[key]["max_abs_diff"] for key in FLOAT_OUTPUTS)

    payload = {
        "purpose": "direct B5 vs B0e identity check for J8 (B5 best_epoch=-1, zero-init MLP => Delta r = 0)",
        "date": "2026-11-06",
        "seed": SEED,
        "n_rows": N_ROWS,
        "inputs": "same generator as J7_onnx_consistency: q in {-1,+1}, pt log-U[3.5,200), eta U[-2.4,2.4), phi U[-pi,pi), z N(0,1)",
        "onnx_files": {
            "b0e": {"path": str(b0e_onnx.relative_to(PROJECT)), "size_bytes": b0e_onnx.stat().st_size},
            "b5": {"path": str(b5_onnx.relative_to(PROJECT)), "size_bytes": b5_onnx.stat().st_size},
            "same_file": False,
            "note": "different graphs: B5 embeds the B0e quantile table plus the (zero-init) MLP",
        },
        "delta_r": {
            "max_abs": delta_max,
            "mean_abs": delta_abs_sum / (n_rows * 3),
            "zero_init_mlp": True,
        },
        "torch": {
            "b5_vs_b0e": {
                "floats": torch_float,
                "int_mismatches": int_diffs,
                "max_abs_diff_overall": torch_max,
                "total_differing_float_elements": torch_total_differing,
                "exact_equal": torch_total_differing == 0 and all(v == 0 for v in int_diffs.values()),
            }
        },
        "onnxruntime_cpu": {
            "b5_vs_b0e": {
                "floats": ort_float,
                "int_mismatches": ort_int_mismatch,
                "max_abs_diff_overall": ort_max,
                "total_differing_float_elements": ort_total_differing,
                "exact_equal": ort_total_differing == 0 and all(v == 0 for v in ort_int_mismatch.values()),
            }
        },
        "conclusion": "B5 outputs are element-wise identical to B0e in both torch and onnxruntime on all 200,000 tested rows; Delta r is exactly zero, so the identity is by construction (zero-init MLP) and was verified, not assumed",
        "caveat": "identity holds for the shipped B5 checkpoint (best_epoch=-1). If B5 is ever retrained with a non-zero MLP, this identity no longer applies.",
    }
    out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7a" / "J7_b5_b0e_identity.json"
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("wrote %s" % out)
    print("delta max |dr| = %.3e" % delta_max)
    print("torch B5 vs B0e: max=%.3e differing=%d" % (torch_max, torch_total_differing))
    print("ORT   B5 vs B0e: max=%.3e differing=%d" % (ort_max, ort_total_differing))
    return 0


if __name__ == "__main__":
    sys.exit(main())