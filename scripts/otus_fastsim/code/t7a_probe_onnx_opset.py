# -*- coding: utf-8 -*-
"""One-off probe: opset version written by torch legacy ONNX exporter."""
import onnx, glob, os
for p in ["D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_io_v1.onnx", os.path.join(os.environ.get("TEMP","/tmp"), "t7a_erf_probe.onnx")]:
    m = onnx.load(p)
    print(p, "ir", m.ir_version, "opset", [(o.domain, o.version) for o in m.opset_import], "size", os.path.getsize(p))
