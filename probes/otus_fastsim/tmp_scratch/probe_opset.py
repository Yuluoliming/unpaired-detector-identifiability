import os
import numpy as np, torch
from otus_fastsim.models.stub_gauss import StubGauss
m = StubGauss(); m.eval()
n = 4
def tensors(n):
    return (torch.tensor([1,-1,1,-1][:n], dtype=torch.int8),
            torch.tensor([4.0, 12.0, 60.0, 150.0][:n], dtype=torch.float32),
            torch.tensor([0.2, 0.9, 1.6, -2.2][:n], dtype=torch.float32),
            torch.tensor([0.5, 2.0, -2.5, 3.0][:n], dtype=torch.float32),
            torch.randn((n, 3), dtype=torch.float32))
args = tensors(n)
names_in = ["q","pt","eta","phi","z"]
names_out = ["pt_reco","eta_reco","phi_reco","q_reco","flags"]
dyn = {k: {0: "n"} for k in names_in + names_out}
import onnx, onnxruntime as ort
for opset in (17, 18, 20, 21):
    out = f"tmp/probe_op{opset}.onnx"
    try:
        torch.onnx.export(m, args, out, input_names=names_in, output_names=names_out,
                          opset_version=opset, dynamic_axes=dyn, dynamo=False)
        model = onnx.load(out)
        sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
        n2 = 3
        feed = dict(zip(names_in, [t[:n2].numpy() if i < 4 else t[:n2].numpy() for i, t in enumerate(tensors(4))]))
        got = sess.run(None, feed)
        print(f"opset {opset}: exported, ir={model.ir_version}, opset={[o.version for o in model.opset_import]}, batch3 ok shapes={[g.shape for g in got]}")
    except Exception as exc:
        print(f"opset {opset}: FAILED {type(exc).__name__}: {str(exc)[:300]}")
print("default opset used by torch:", torch.onnx.export.__defaults__ if hasattr(torch.onnx.export, "__defaults__") else "n/a")
print("onnx version", onnx.__version__, "ort", ort.__version__)
