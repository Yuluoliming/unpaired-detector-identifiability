"""Export the B0 Gauss model to ONNX and record the parity/artefact summary (H3)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from otus_fastsim import export, paths
from otus_fastsim.models.b0_gauss import default_params_path, from_params_json

OUT = paths.artifacts_root() / "b0_gauss_io_v1.onnx"
SUMMARY = paths.workspace_root() / "studies" / "otus_fastsim" / "verify" / "T6" / "H3_export_result.json"


def main() -> int:
    started = time.perf_counter()
    model = from_params_json()
    model.eval()
    result = export.export_model(
        model=model,
        filename="b0_gauss_io_v1.onnx",
        selfcheck=True,
    )
    elapsed = time.perf_counter() - started
    payload = {
        "onnx_path": str(result.path),
        "onnx_sha256": result.sha256,
        "onnx_size_bytes": result.size_bytes,
        "opset": result.opset,
        "parity": dict(result.parity),
        "metadata": dict(result.metadata),
        "params_path": str(default_params_path()),
        "export_elapsed_s": round(elapsed, 3),
    }
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("onnx_path", "onnx_sha256", "onnx_size_bytes", "opset", "parity", "export_elapsed_s")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
