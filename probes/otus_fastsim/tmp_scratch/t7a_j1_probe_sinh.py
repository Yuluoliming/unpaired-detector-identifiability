
import torch, onnx, warnings
class M(torch.nn.Module):
    def forward(self, x):
        return torch.sinh(x) * 2.0
for opset in (21, 20, 18):
    try:
        with warnings.catch_warnings(record=True) as ws:
            warnings.simplefilter("always")
            torch.onnx.export(M().eval(), (torch.randn(4,3),), f"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/sinh_{opset}.onnx",
                              opset_version=opset, dynamo=False, input_names=["x"], output_names=["y"])
        m = onnx.load(f"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/sinh_{opset}.onnx")
        print(opset, "OK opset_import", [(o.domain, o.version) for o in m.opset_import], "ops", sorted({n.op_type for n in m.graph.node}))
    except Exception as exc:
        print(opset, "FAIL", type(exc).__module__ + "." + type(exc).__name__, str(exc)[-300:])
