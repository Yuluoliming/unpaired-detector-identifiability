
import inspect, traceback, os, json
import torch
from zuko.flows import NSF

print("=== torch.onnx.export signature ===")
print(inspect.signature(torch.onnx.export))

torch.manual_seed(20261106)

class CNFSampler(torch.nn.Module):
    def __init__(self, flow, asinh_s=None):
        super().__init__()
        self.flow = flow
        self.asinh_s = asinh_s
    def forward(self, c, z):
        t = self.flow.transform(c)
        r = t.inv(z)
        if self.asinh_s is not None:
            r = torch.cat([torch.sinh(r[:, :1]) * self.asinh_s, r[:, 1:]], dim=-1)
        return r

flow = NSF(features=3, context=5, bins=8, transforms=4,
           hidden_features=(128, 128, 128), randperm=True)
model = CNFSampler(flow).eval()
c = torch.randn(4, 5); z = torch.randn(4, 3)
with torch.no_grad():
    out = model(c, z)
print("out", out.shape)

os.makedirs("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe", exist_ok=True)

def try_export(tag, **kw):
    path = f"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/{tag}.onnx"
    try:
        torch.onnx.export(model, (c, z), path, opset_version=21,
                          input_names=["c", "z"], output_names=["r"],
                          dynamic_axes={"c": {0: "n"}, "z": {0: "n"}, "r": {0: "n"}},
                          **kw)
        print(tag, "OK size", os.path.getsize(path))
        import onnx
        g = onnx.load(path).graph
        ops = sorted({n.op_type for n in g.node})
        print(tag, "ops", ops, "n_nodes", len(g.node))
        return path
    except Exception as e:
        print(tag, "FAIL", type(e).__name__, str(e)[:2000])
        print(traceback.format_exc()[-3000:])
        return None

p1 = try_export("legacy", dynamo=False)

if p1:
    import onnxruntime as ort, numpy as np
    sess = ort.InferenceSession(p1, providers=["CPUExecutionProvider"])
    o = sess.run(None, {"c": c.numpy(), "z": z.numpy()})[0]
    print("parity legacy max", float(np.abs(o - out.detach().numpy()).max()))

# dynamo
try:
    path = "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/dynamo.onnx"
    torch.onnx.export(model, (c, z), path, opset_version=21, dynamo=True,
                      input_names=["c", "z"], output_names=["r"],
                      dynamic_axes={"c": {0: "n"}, "z": {0: "n"}, "r": {0: "n"}})
    print("dynamo OK size", os.path.getsize(path))
    import onnx
    g = onnx.load(path).graph
    ops = sorted({n.op_type for n in g.node})
    print("dynamo ops", ops, "n_nodes", len(g.node))
except Exception as e:
    print("dynamo FAIL", type(e).__name__, str(e)[:3000])
    print(traceback.format_exc()[-4000:])
