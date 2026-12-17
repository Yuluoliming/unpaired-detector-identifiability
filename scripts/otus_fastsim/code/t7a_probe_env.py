# -*- coding: utf-8 -*-
"""T7a J7 environment probe: GPU availability and erf/exp ONNX parity.

One-off diagnostic, kept for the record. Run with repo/.venv python.
"""
from __future__ import annotations

import os
import tempfile

import numpy as np
import torch


class ErfModule(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.erf(x)


def main() -> None:
    print("torch", torch.__version__, "cuda available", torch.cuda.is_available())
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print("gpu", torch.cuda.get_device_name(0), f"{props.total_memory / 2**30:.1f} GiB")

    module = ErfModule().eval()
    x = torch.linspace(-4.0, 4.0, 1001, dtype=torch.float32)
    path = os.path.join(tempfile.gettempdir(), "t7a_erf_probe.onnx")
    torch.onnx.export(
        module,
        (x,),
        path,
        opset_version=21,
        dynamo=False,
        input_names=["x"],
        output_names=["y"],
        dynamic_axes={"x": {0: "n"}},
    )
    import onnxruntime as ort

    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    got = session.run(None, {"x": x.numpy()})[0]
    ref = module(x).numpy()
    print("erf max abs diff", float(np.max(np.abs(got - ref))), "bitwise equal", bool(np.array_equal(got, ref)))


if __name__ == "__main__":
    main()
