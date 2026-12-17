"""Collect the T7a J7 baseline facts into verify/T7a/J7_baselines.json.

All numbers are read back from the generated artifacts and the recorded
training / ONNX-consistency outputs; nothing is typed in by hand.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT / "repo"
ART = REPO / "artifacts"
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7a"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact(path: Path) -> dict:
    return {
        "path": str(path.relative_to(PROJECT)),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> int:
    b0phi = json.loads((ART / "b0phi_params_v1.json").read_text(encoding="utf-8"))
    b0e = json.loads((ART / "b0e_quantiles_v1.json").read_text(encoding="utf-8"))
    consistency = json.loads((VERIFY / "J7_onnx_consistency.json").read_text(encoding="utf-8"))
    curve_path = VERIFY / "J7_b5_training.json"
    curve = json.loads(curve_path.read_text(encoding="utf-8")) if curve_path.is_file() else None
    overfit_path = VERIFY / "J7_b5_overfit_check.json"
    overfit = json.loads(overfit_path.read_text(encoding="utf-8")) if overfit_path.is_file() else None
    identity_path = VERIFY / "J7_b5_b0e_identity.json"
    identity = json.loads(identity_path.read_text(encoding="utf-8")) if identity_path.is_file() else None

    import torch

    ckpt = torch.load(ART / "b5_refine_v1.pt", map_location="cpu", weights_only=False)

    models = {
        "B0phi": {
            "model_id": b0phi["model_id"],
            "torch_class": "otus_fastsim.models.b0phi_gauss:B0phiGauss",
            "params": artifact(ART / "b0phi_params_v1.json"),
            "onnx": artifact(ART / "b0phi_gauss_io_v1.onnx"),
            "base_table": b0phi["base_table"],
            "phi_fit": b0phi["phi_fit"],
            "phi_bins": b0phi["phi_bins"],
            "summary": b0phi["summary"],
        },
        "B0e": {
            "model_id": b0e["model_id"],
            "torch_class": "otus_fastsim.models.b0e_empirical:B0eEmpirical",
            "metadata": artifact(ART / "b0e_quantiles_v1.json"),
            "table": artifact(ART / "b0e_quantiles_v1.npz"),
            "onnx": artifact(ART / "b0e_empirical_io_v1.onnx"),
            "quantiles": b0e["quantiles"],
            "quantisation": b0e["quantisation"],
            "base_table": b0e.get("base_table"),
        },
        "B5": {
            "model_id": ckpt["model_id"],
            "format": ckpt["format"],
            "torch_class": "otus_fastsim.models.b5_refine:B5Refine",
            "torch_loader": "from_artifacts(weights_path, table_path, metadata_path)",
            "weights": artifact(ART / "b5_refine_v1.pt"),
            "onnx": artifact(ART / "b5_refine_io_v1.onnx"),
            "parameter_count": curve["model"]["n_parameters"] if curve else None,
            "mlp_config": ckpt["mlp_config"],
            "condition_components": ["q", "inv_pt", "eta", "sin_phi", "cos_phi"],
            "train_info": ckpt["train_info"],
            "training_curve": str(curve_path.relative_to(PROJECT)) if curve else None,
        },
    }

    interpretations = [
        "§3.1 B0phi: the frozen B0 per-cell median is kept as the intercept; only a and b are fitted, by unweighted least squares on the 12 equal-width gen-phi bin medians at the bin centres (PREREG says 'med + a cos phi + b sin phi' with a,b from least squares and leaves the intercept/weights implicit).",
        "§3.1 B0phi: phi is the gen-phi input folded to (-pi, pi]; bins are 12 equal-width intervals over [-pi, pi) with bin index clip(floor((phi+pi)/(2*pi)*12), 0, 11). Outside buckets (|eta| >= 2.4 or pT outside the grid) are fitted with the same procedure; sigma68, d_eta, d_phi are copied bit-exactly from B0 and every cell/outside n, med and sigma68 were verified identical to the frozen B0 table before writing.",
        "§3.1 B0e: 1,001 equally spaced probabilities p_k = k/1000 including the 0 and 1 endpoints; per-cell per-component empirical quantiles of the train residuals (numpy linear interpolation); table stored as float32, so the only quantisation is float32 rounding (max |quantisation error| recorded).",
        "§3.1 B0e: u = Phi(z) implemented as 0.5*(1+erf(z/sqrt(2))) so the ONNX graph only needs the standard Erf operator; the table lookup and linear interpolation use Gather/Floor/Clamp arithmetic on the flattened [cell, component, quantile] table.",
        "§3.2 B5: PREREG does not state the dimension of Delta r; this implementation uses a three-component vector (r_k, d_eta, d_phi), because r and the B0e samples are three-component and Fast Perfekt refines the whole residual vector. Delta r is added to all three components and the regulariser is 1e-3 * mean(||Delta r||^2) over all three components.",
        "§3.2 B5: the MMD^2 is evaluated on the raw physical residual triple (r_k, d_eta, d_phi), matching repo metrics v1 / T6 compare_cells; because d_eta and d_phi are O(1e-4) against r_k = O(1e-2), the kernel is dominated by r_k and the learnable margin for the correction is small. This follows the PREREG text (no normalisation is prescribed for the MMD space) and the single permitted configuration was not tuned.",
        "§3.2 B5: 'val MMD^2' is the mean over the 40 D4 x charge cells of the sum of the 0.5x/1x/2x truth-median-distance MMD^2 values (same bandwidth set as the training loss); each cell contributes a fixed val subsample of at most 4,096 rows with a fixed z seed, and the 1x-band value is also reported separately.",
        "§3.2 B5: early stopping starts from the B0e state (Delta r = 0, best_epoch = -1); if no epoch improves on the initial val MMD^2, the saved weights emit Delta r = 0, i.e. B5 equals B0e by construction rather than by a post-hoc choice.",
    ]

    payload = {
        "task": "T7a J7 - three new baselines B0phi / B0e / B5",
        "date": "2026-11-06",
        "seed": 20261106,
        "prereg": "docs/PREREG_G2.md §3.1, §3.2",
        "schema": "C:/Users/AhrixMarin/Desktop/otus_program/configs/otus_fastsim/schema/io_v1.yaml",
        "models": models,
        "prereg_interpretations": interpretations,
        "implementation_correctness": {
            "file": str(overfit_path.relative_to(PROJECT)) if overfit else None,
            "status": overfit["status"] if overfit else None,
            "injected_shift": overfit["setup"]["injected_shift"] if overfit else None,
            "steps": overfit["setup"]["steps"] if overfit else None,
            "initial_probe_mmd": overfit["initial"]["probe_mmd"] if overfit else None,
            "final_probe_mmd": overfit["final"]["probe_mmd"] if overfit else None,
            "final_delta_mean": overfit["final"]["delta_mean"] if overfit else None,
        } if overfit else None,
        "b5_b0e_identity": {
            "file": str(identity_path.relative_to(PROJECT)) if identity else None,
            "n_rows": identity["n_rows"] if identity else None,
            "delta_r_max_abs": identity["delta_r"]["max_abs"] if identity else None,
            "torch_exact_equal": identity["torch"]["b5_vs_b0e"]["exact_equal"] if identity else None,
            "onnxruntime_exact_equal": identity["onnxruntime_cpu"]["b5_vs_b0e"]["exact_equal"] if identity else None,
        } if identity else None,
        "deviations": [],
        "onnx_consistency": {
            "file": str((VERIFY / "J7_onnx_consistency.json").relative_to(PROJECT)),
            "n_rows": consistency["n_rows"],
            "seed": consistency["seed"],
            "per_model": {
                key: {
                    "onnx": value["onnx_path"],
                    "onnx_size_bytes": value["onnx_size_bytes"],
                    "max_abs_diff_overall": value["max_abs_diff_overall"],
                    "floats": value["floats"],
                    "int_exact_mismatches": value["int_exact_mismatches"],
                }
                for key, value in consistency["models"].items()
            },
        },
    }
    out = VERIFY / "J7_baselines.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())