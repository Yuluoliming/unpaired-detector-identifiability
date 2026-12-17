
import os, traceback, torch, torch.nn as nn
from zuko.flows import NSF

os.makedirs("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe", exist_ok=True)
torch.manual_seed(20261106)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 3))
    def forward(self, c, z):
        return self.net(torch.cat([c, z], dim=-1))

m = MLP().eval()
c = torch.randn(4, 5); z = torch.randn(4, 3)
try:
    torch.onnx.export(m, (c, z), "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/mlp_dynamo.onnx", opset_version=21, dynamo=True,
                      input_names=["c","z"], output_names=["r"])
    print("MLP dynamo OK", os.path.getsize("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/mlp_dynamo.onnx"))
except Exception as e:
    print("MLP dynamo FAIL", type(e).__name__, str(e)[:400])

class CNF(nn.Module):
    def __init__(self, flow):
        super().__init__(); self.flow = flow
    def forward(self, c, z):
        return self.flow.transform(c).inv(z)

flow = NSF(features=3, context=5, bins=8, transforms=4, hidden_features=(128,128,128), randperm=True)
m2 = CNF(flow).eval()

# A: torch.export strict
try:
    ep = torch.export.export(m2, (c, z))
    print("torch.export strict OK, out_spec", type(ep.call_spec.out_spec))
except Exception as e:
    print("torch.export strict FAIL", type(e).__name__, str(e)[:1200])

# B: dynamo with optimize=False
for optimize in (False, True):
    try:
        torch.onnx.export(m2, (c, z), f"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/nsf_opt{int(optimize)}.onnx", opset_version=20,
                          dynamo=True, optimize=optimize, input_names=["c","z"], output_names=["r"])
        print(f"dynamo optimize={optimize} OK", os.path.getsize(f"C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/nsf_opt{int(optimize)}.onnx"))
    except Exception as e:
        print(f"dynamo optimize={optimize} FAIL", type(e).__name__, str(e)[:300])
