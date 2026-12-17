# -*- coding: utf-8 -*-
"""One-off: re-export the cut-B stub artifact and verify torch<->ORT parity."""
import json
from pathlib import Path

from otus_fastsim.export import export_model, parity_check, read_metadata
from otus_fastsim.models.stub_gauss import StubGauss

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
GOLDEN = REPO / "tests" / "golden" / "golden_values.json"
TARGET = REPO / "artifacts" / "stub_gauss_io_v1.onnx"

result = export_model(out=TARGET, golden=GOLDEN, selfcheck=True)
print(json.dumps(result.as_json(), indent=2))

meta = read_metadata(TARGET)
print("metadata r_k_variant:", meta.get("r_k_variant"))
print("metadata cut keys:", {k: v for k, v in meta.items() if "r_k" in k or "sample" in k})

diffs = parity_check(StubGauss(GOLDEN), TARGET)
print("parity:", json.dumps(diffs))
assert meta["r_k_variant"] == "pass_dxy_eq_1"
print("OK")
