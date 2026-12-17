# -*- coding: utf-8 -*-
import tempfile
from pathlib import Path
from otus_fastsim.export import export_model, default_model_path, MODEL_FILENAME
from otus_fastsim.models.stub_gauss import StubGauss

tmp = Path(tempfile.mkdtemp())
r = export_model(out=tmp / "x.onnx", selfcheck=False)
print("default:", r.metadata["model_id"], r.path.name, r.opset)
m = StubGauss()
r2 = export_model(model=m, out=tmp / "y.onnx", selfcheck=False)
print("custom:", r2.metadata["model_id"], r2.path.name)
print("default filename:", default_model_path().name == MODEL_FILENAME, default_model_path("b0.onnx").name)
