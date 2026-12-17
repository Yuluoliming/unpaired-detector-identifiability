
import os, traceback, torch, torch.nn as nn
from zuko.flows import NSF
os.makedirs("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe", exist_ok=True)
torch.manual_seed(20261106)
c = torch.randn(4, 5); z = torch.randn(4, 3)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 3))
    def forward(self, c, z):
        return self.net(torch.cat([c, z], dim=-1))
class MLPT(MLP):
    def forward(self, c, z):
        return (super().forward(c, z),)

m = MLP().eval()
ep = torch.export.export(m, (c, z))
print("out_spec", type(ep.call_spec.out_spec))
for tag, prog in [("default", ep)]:
    try:
        prog.run_decompositions({})
        print(tag, "run_decompositions OK")
    except Exception as e:
        print(tag, "run_decompositions FAIL", type(e).__name__, str(e)[:200])

mt = MLPT().eval()
try:
    torch.onnx.export(mt, (c, z), "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/mlp_tuple.onnx", opset_version=21, dynamo=True,
                      input_names=["c","z"], output_names=["r"])
    print("MLP tuple-output dynamo OK", os.path.getsize("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/mlp_tuple.onnx"))
    import onnx
    g = onnx.load("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/mlp_tuple.onnx")
    print("outputs", [o.name for o in g.graph.output])
except Exception as e:
    print("MLP tuple-output dynamo FAIL", type(e).__name__, str(e)[:500])

class CNFT(nn.Module):
    def __init__(self, flow):
        super().__init__(); self.flow = flow
    def forward(self, c, z):
        return (self.flow.transform(c).inv(z),)

flow = NSF(features=3, context=5, bins=8, transforms=4, hidden_features=(128,128,128), randperm=True)
m2 = CNFT(flow).eval()
try:
    torch.onnx.export(m2, (c, z), "C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/nsf_tuple.onnx", opset_version=21, dynamo=True,
                      input_names=["c","z"], output_names=["r"])
    print("NSF tuple-output dynamo OK", os.path.getsize("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/nsf_tuple.onnx"))
    import onnx
    g = onnx.load("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t7a_j1_onnx_probe/nsf_tuple.onnx")
    print("opset", [(o.domain, o.version) for o in g.opset_import])
    print("ops", sorted({n.op_type for n in g.graph.node}))
except Exception as e:
    print("NSF tuple-output dynamo FAIL", type(e).__name__, str(e)[:700])
