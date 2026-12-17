#!/usr/bin/env python
"""T7b S10: export the 12 KSIM configurations to ONNX and check torch/ORT parity.

Every configuration is rebuilt from its checkpoint (repo/artifacts/ksim/<name>/
model.pt) and exported through otus_fastsim.export.export_model with
dynamo=False and opset 21.  The built-in 7-row self check is skipped because the
sampled reco_pT can legitimately be zero for invalid rows (flags bit 3); instead
the parity check below compares the standardised residuals implied by both
backends on 200,000 random rows and requires max |diff| <= 1e-4 (PREREG_G2
v1.2 section 3.3), excluding rows either backend flags invalid.

The export block is written to verify/T7b/S10_export_speed.json; the speed block
is added later by code/t7b_s10_speed.py without touching the export block.

Usage (workspace root):
    repo\.venv\Scripts\python.exe code\t7b_s10_export.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from otus_fastsim import export  # noqa: E402
from otus_fastsim.models import ksim  # noqa: E402

NORM_JSON = REPO / "artifacts" / "ksim" / "normalisation_v1.json"
CHECKPOINT_DIR = REPO / "artifacts" / "ksim"
OUT_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "S10_export_speed.json"

SEED = 20261106
N_ROWS = 200_000
TOLERANCE = 1e-4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(name: str, checkpoint_dir: Path = CHECKPOINT_DIR) -> tuple[torch.nn.Module, dict]:
    checkpoint = checkpoint_dir / name / "model.pt"
    if not checkpoint.is_file():
        raise SystemExit("missing checkpoint: %s" % checkpoint)
    model = ksim.load_checkpoint(checkpoint)
    normaliser = ksim.load_normalisation(NORM_JSON)
    built = ksim.build_model(name, normaliser, config=model["config"])
    built.load_state_dict(model["state_dict"])
    built.eval()
    return built, model


def make_inputs(n: int, seed: int) -> dict:
    generator = np.random.default_rng(seed)
    q = np.where(generator.random(n) < 0.5, -1.0, 1.0).astype(np.int8)
    pt = np.exp(generator.uniform(np.log(3.5), np.log(200.0), n)).astype(np.float32)
    eta = generator.uniform(-2.4, 2.4, n).astype(np.float32)
    phi = generator.uniform(-np.pi, np.pi, n).astype(np.float32)
    z = generator.standard_normal((n, 3)).astype(np.float32)
    return {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z}


def residuals(gen_pt, gen_eta, gen_phi, out) -> dict:
    pt_reco = np.asarray(out["pt_reco"], dtype=np.float64)
    safe = np.where(pt_reco > 0.0, pt_reco, np.nan)
    r_k = gen_pt / safe - 1.0
    return {
        "r_k": r_k,
        "d_eta": np.asarray(out["eta_reco"], dtype=np.float64) - gen_eta,
        "d_phi": np.asarray(out["phi_reco"], dtype=np.float64) - gen_phi,
    }


def fold_phi(phi):
    return np.mod(phi + np.pi, 2.0 * np.pi) - np.pi


def standardised(res, normaliser) -> np.ndarray:
    sigma = np.asarray(normaliser.sigma68.detach().cpu(), dtype=np.float64).reshape(-1)
    columns = [res["r_k"] / sigma[0], res["d_eta"] / sigma[1], res["d_phi"] / sigma[2]]
    return np.stack(columns, axis=1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=",".join(ksim.CONFIGS))
    parser.add_argument("--rows", type=int, default=N_ROWS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", default=str(OUT_JSON))
    parser.add_argument("--checkpoint-dir", default=str(CHECKPOINT_DIR))
    parser.add_argument("--no-export", action="store_true")
    args = parser.parse_args(argv)

    torch.set_num_threads(8)
    checkpoint_dir = Path(args.checkpoint_dir)
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = REPO / checkpoint_dir
    names = [item.strip() for item in args.configs.split(",") if item.strip()]
    import onnxruntime as ort

    inputs = make_inputs(args.rows, args.seed)
    torch_inputs = {
        "q": torch.from_numpy(inputs["q"]),
        "pt": torch.from_numpy(inputs["pt"]),
        "eta": torch.from_numpy(inputs["eta"]),
        "phi": torch.from_numpy(inputs["phi"]),
        "z": torch.from_numpy(inputs["z"]),
    }
    payload = {
        "schema": "t7b_s10_export_speed/v1",
        "task": "T7b S10: KSIM ONNX export, torch/ORT consistency and C6 speed",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "export": {},
        "consistency": {},
        "speed": None,
        "notes": [
            "Parity compares the standardised residual implied by each backend (r_k / sigma68, d_eta / sigma68, d_phi / sigma68) on the same random rows; on rows where either backend sets flags bit 3 the reco_pT is zero by convention and the row is excluded.",
            "asinh pre-transform is part of the model: the graph maps z to physical residuals, so the parity metric is evaluated after the inverse transform.",
        ],
    }
    for name in names:
        config = ksim.CONFIGS[name]
        model, checkpoint = load_model(name, checkpoint_dir)
        target = checkpoint_dir / name / "model.onnx"
        record = {
            "family": config["family"],
            "config": dict(config),
            "checkpoint": {
                "path": str((checkpoint_dir / name / "model.pt").relative_to(ROOT)),
                "sha256": sha256_file(checkpoint_dir / name / "model.pt"),
            },
            "n_params": int(sum(parameter.numel() for parameter in model.parameters())),
        }
        if not args.no_export:
            result = export.export_model(model=model, out=target, selfcheck=False)
            record["export"] = {
                "path": str(target.relative_to(ROOT)),
                "size_bytes": int(result.size_bytes),
                "sha256": result.sha256,
                "opset": int(result.opset),
                "metadata": result.metadata,
            }
            print(
                "[s10] exported %s (%d B)"
                % (name, result.size_bytes),
                flush=True,
            )
        with torch.no_grad():
            out_torch = model(
                torch_inputs["q"],
                torch_inputs["pt"],
                torch_inputs["eta"],
                torch_inputs["phi"],
                torch_inputs["z"],
            )
        out_torch = {key: value.detach().cpu().numpy() for key, value in out_torch.items()}
        session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        feed = {name_: inputs[name_] for name_ in ("q", "pt", "eta", "phi", "z")}
        ort_out = session.run(None, feed)
        output_names = [item.name for item in session.get_outputs()]
        out_ort = dict(zip(output_names, ort_out))

        gen_pt = inputs["pt"].astype(np.float64)
        gen_eta = inputs["eta"].astype(np.float64)
        gen_phi = inputs["phi"].astype(np.float64)
        res_torch = residuals(gen_pt, gen_eta, gen_phi, out_torch)
        residual_gap = np.max(
            np.abs(
                np.stack([res_torch[key] for key in ("r_k", "d_eta", "d_phi")], axis=1)
                - np.stack(
                    [
                        residuals(gen_pt, gen_eta, gen_phi, out_ort)[key]
                        for key in ("r_k", "d_eta", "d_phi")
                    ],
                    axis=1,
                )
            )
        )
        flags_torch = np.asarray(out_torch["flags"], dtype=np.uint8)
        flags_ort = np.asarray(out_ort["flags"], dtype=np.uint8)
        invalid = ((flags_torch | flags_ort) & 8) != 0
        reco_pt = np.asarray(out_torch["pt_reco"], dtype=np.float64)
        invalid |= reco_pt <= 0.0
        std_torch = standardised(res_torch, model.norm)
        std_ort = standardised(residuals(gen_pt, gen_eta, gen_phi, out_ort), model.norm)
        valid = ~invalid
        diffs = np.abs(std_torch[valid] - std_ort[valid])
        per_component = {}
        for index, label in enumerate(("r_k", "d_eta", "d_phi")):
            column = diffs[:, index]
            per_component[label] = {
                "max_abs": float(np.max(column)) if column.size else None,
                "mean_abs": float(np.mean(column)) if column.size else None,
                "n_gt_tolerance": int(np.sum(column > TOLERANCE)),
            }
        max_abs = float(np.max(diffs)) if diffs.size else None
        sigma = np.asarray(model.norm.sigma68.detach().cpu(), dtype=np.float64).reshape(-1)
        phi_abs = np.abs(
            np.asarray(out_torch["phi_reco"], dtype=np.float64)
            - np.asarray(out_ort["phi_reco"], dtype=np.float64)
        )
        eta_abs = np.abs(
            np.asarray(out_torch["eta_reco"], dtype=np.float64)
            - np.asarray(out_ort["eta_reco"], dtype=np.float64)
        )
        ulp_phi = float(np.spacing(np.float32(np.pi)))
        ulp_eta = float(np.spacing(np.float32(2.4)))
        rows_max = diffs.max(axis=1) if diffs.size else np.zeros(0)
        diagnostics = {
            "sigma68": [float(item) for item in sigma],
            "float32_ulp_phi_at_pi": ulp_phi,
            "float32_ulp_eta_at_2p4": ulp_eta,
            "ulp_phi_standardised": float(ulp_phi / sigma[2]),
            "ulp_eta_standardised": float(ulp_eta / sigma[1]),
            "phi_abs_max": float(np.max(phi_abs)) if phi_abs.size else None,
            "eta_abs_max": float(np.max(eta_abs)) if eta_abs.size else None,
            "phi_abs_max_in_ulp": float(np.max(phi_abs) / ulp_phi) if phi_abs.size else None,
            "eta_abs_max_in_ulp": float(np.max(eta_abs) / ulp_eta) if eta_abs.size else None,
            "fraction_gt_tolerance": {
                label: (
                    float(np.mean(diffs[:, index] > TOLERANCE)) if diffs.size else None
                )
                for index, label in enumerate(("r_k", "d_eta", "d_phi"))
            },
            "fraction_rows_all_within_tolerance": (
                float(np.mean(rows_max <= TOLERANCE)) if rows_max.size else None
            ),
            "median_row_max": float(np.median(rows_max)) if rows_max.size else None,
            "p999_row_max": float(np.percentile(rows_max, 99.9)) if rows_max.size else None,
        }
        record["consistency"] = {
            "diagnostics": diagnostics,
            "n_rows": int(args.rows),
            "n_excluded_invalid": int(np.sum(invalid)),
            "tolerance": TOLERANCE,
            "max_abs_standardised": max_abs,
            "per_component": per_component,
            "passed": bool(max_abs is not None and max_abs <= TOLERANCE),
            "raw_residual_max_abs": float(residual_gap),
            "reco_pT_relative_max_abs": float(
                np.max(
                    np.abs(
                        np.asarray(out_torch["pt_reco"], dtype=np.float64)
                        - np.asarray(out_ort["pt_reco"], dtype=np.float64)
                    )
                    / np.maximum(gen_pt, 1e-12)
                )
            ),
            "q_reco_mismatch": int(np.sum(np.asarray(out_torch["q_reco"]) != np.asarray(out_ort["q_reco"]))),
            "flags_mismatch": int(np.sum(flags_torch != flags_ort)),
            "onnx": {
                "path": str(target.relative_to(ROOT)),
                "size_bytes": int(target.stat().st_size),
                "sha256": sha256_file(target),
                "providers": session.get_providers(),
            },
        }
        payload["export"][name] = record
        payload["consistency"][name] = record["consistency"]
        print(
            "[s10] %s parity max=%.3e excluded=%d passed=%s"
            % (name, max_abs if max_abs is not None else float("nan"), int(np.sum(invalid)), record["consistency"]["passed"]),
            flush=True,
        )
    payload["summary"] = {
        "n_configs": len(payload["consistency"]),
        "n_passed": int(sum(1 for item in payload["consistency"].values() if item["passed"])),
        "failed": [name for name, item in payload["consistency"].items() if not item["passed"]],
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        previous = json.loads(out_path.read_text(encoding="utf-8"))
        if isinstance(previous, dict) and previous.get("speed"):
            payload["speed"] = previous["speed"]
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False))
    return 0 if not payload["summary"]["failed"] else 6


if __name__ == "__main__":
    raise SystemExit(main())
