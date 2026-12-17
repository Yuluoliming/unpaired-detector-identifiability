# -*- coding: utf-8 -*-
"""T7b S3: export the three v2 baseline models to ONNX (io_v1, opset 21).

Loads the v2 parameter artifacts explicitly through the model classes' explicit
path constructors (B0Gauss.from_params_json / B0phiGauss.from_params_json /
B0eEmpirical.from_artifacts); the v1 default paths are never touched.  Export
goes through otus_fastsim.export.export_model (torch.onnx.export with
dynamo=False) and runs the built-in 7-row parity self-check.

Prints one JSON document with path / sha256 / size / opset / parity / metadata
for each model; the same numbers are recorded in
verify/T7b/S3_baselines_v2.json by t7b_s3_report.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent / "repo"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from otus_fastsim import export, paths  # noqa: E402
from otus_fastsim.models.b0_gauss import B0Gauss  # noqa: E402
from otus_fastsim.models.b0phi_gauss import B0phiGauss  # noqa: E402
from otus_fastsim.models.b0e_empirical import B0eEmpirical  # noqa: E402

ARTIFACTS = REPO_ROOT / "artifacts"
B0_PARAMS = ARTIFACTS / "b0_gauss_params_v2.json"
B0PHI_PARAMS = ARTIFACTS / "b0phi_params_v2.json"
B0E_TABLE = ARTIFACTS / "b0e_quantiles_v2.npz"
B0E_META = ARTIFACTS / "b0e_quantiles_v2.json"


def build_jobs():
    return [
        ("b0_gauss", B0Gauss.from_params_json(B0_PARAMS), ARTIFACTS / "b0_gauss_io_v2.onnx"),
        ("b0phi_gauss", B0phiGauss.from_params_json(B0PHI_PARAMS), ARTIFACTS / "b0phi_gauss_io_v2.onnx"),
        ("b0e_empirical", B0eEmpirical.from_artifacts(B0E_TABLE, B0E_META), ARTIFACTS / "b0e_empirical_io_v2.onnx"),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Export the v2 baseline models to ONNX")
    parser.add_argument("--no-selfcheck", action="store_true")
    args = parser.parse_args(argv)

    out = []
    for name, model, target in build_jobs():
        if str(model.params_version) != "v2":
            raise AssertionError("%s: params_version=%r != v2" % (name, model.params_version))
        if str(model.cut.get("name")) != "Bprime":
            raise AssertionError("%s: cut=%r != Bprime" % (name, model.cut.get("name")))
        result = export.export_model(model=model, out=target, selfcheck=not args.no_selfcheck)
        out.append({
            "model": name,
            "onnx_path": "artifacts/" + target.name,
            "onnx_size_bytes": int(result.size_bytes),
            "onnx_sha256": result.sha256,
            "opset": int(result.opset),
            "parity": result.parity,
            "metadata": result.metadata,
        })
        print("exported %-13s %s  %d B  sha256=%s" % (
            name, target.name, result.size_bytes, result.sha256), file=sys.stderr)
    print(json.dumps({
        "models": out,
        "input_artifacts": {
            "b0_gauss_params_v2.json": paths.sha256_file(B0_PARAMS),
            "b0phi_params_v2.json": paths.sha256_file(B0PHI_PARAMS),
            "b0e_quantiles_v2.npz": paths.sha256_file(B0E_TABLE),
            "b0e_quantiles_v2.json": paths.sha256_file(B0E_META),
        },
    }, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
