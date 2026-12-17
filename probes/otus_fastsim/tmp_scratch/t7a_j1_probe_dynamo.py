
import os, traceback, torch, torch.nn as nn
from zuko.flows import NSF

os.makedirs("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe", exist_ok=True)
torch.manual_seed(20261106)

# 1) trivial MLP model
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(5, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 3))
    def forward(self, c, z):
        return self.net(torch.cat([c, z], dim=-1))

m = MLP().eval()
c = torch.randn(4, 5); z = torch.randn(4, 3)
try:
    torch.onnx.export(m, (c, z), "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/mlp_dynamo.onnx", opset_version=21, dynamo=True,
                      input_names=["c","z"], output_names=["r"], verbose=False)
    print("MLP dynamo OK", os.path.getsize("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/mlp_dynamo.onnx"))
except Exception as e:
    print("MLP dynamo FAIL", type(e).__name__, str(e)[:600])

# 2) NSF model but return tuple
class CNFTuple(nn.Module):
    def __init__(self, flow):
        super().__init__(); self.flow = flow; self.asinh_s = None
    def forward(self, c, z):
        r = self.flow.transform(c).inv(z)
        return torch.cat([torch.sinh(r[:, :1]), r[:, 1:]], dim=-1)

flow = NSF(features=3, context=5, bins=8, transforms=4, hidden_features=(128,128,128), randperm=True)
m2 = CNFTuple(flow).eval()
try:
    torch.onnx.export(m2, (c, z), "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/nsf_dynamo2.onnx", opset_version=20, dynamo=True,
                      input_names=["c","z"], output_names=["r"])
    print("NSF dynamo OK", os.path.getsize("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/nsf_dynamo2.onnx"))
    import onnx
    g = onnx.load("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/nsf_dynamo2.onnx")
    print("opset", [(o.domain, o.version) for o in g.opset_import])
    print("ops", sorted({n.op_type for n in g.graph.node}))
except Exception as e:
    print("NSF dynamo FAIL", type(e).__name__, str(e)[:800])
    tb = traceback.format_exc()
    print(tb[-2500:])
