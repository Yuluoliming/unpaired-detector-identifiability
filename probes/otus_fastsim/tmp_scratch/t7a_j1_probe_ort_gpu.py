
import os, sys, glob
import torch

torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
os.add_dll_directory(torch_lib)
os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")

import onnxruntime as ort
print("ort version", ort.__version__)
print("ort file", ort.__file__)
print("providers", ort.get_available_providers())
try:
    print("cuda device count", ort.get_device())
except Exception as e:
    print("get_device err", repr(e))

# tiny model
import torch.nn as nn, numpy as np
class M(nn.Module):
    def forward(self, x):
        return x * 2 + 1
m = M().eval()
x = torch.randn(2, 3)
p = "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/tiny.onnx"
torch.onnx.export(m, (x,), p, opset_version=20, dynamo=False, input_names=["x"], output_names=["y"])
print("exported", os.path.getsize(p))

for prov in (["CPUExecutionProvider"], ["CUDAExecutionProvider", "CPUExecutionProvider"]):
    try:
        so = ort.SessionOptions()
        so.log_severity_level = 1
        sess = ort.InferenceSession(p, so, providers=prov)
        print("session providers:", sess.get_providers())
        out = sess.run(None, {"x": x.numpy()})[0]
        print("  ok max diff", float(np.abs(out - (x.numpy()*2+1)).max()))
    except Exception as e:
        print("session FAIL", prov, type(e).__name__, str(e)[:1500])
