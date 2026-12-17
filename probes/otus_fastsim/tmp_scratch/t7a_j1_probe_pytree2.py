
import torch, traceback
from torch.utils import _pytree as pytree
import torch.utils._pytree as P

print("module file", P.__file__)
print("has _C pytree:", hasattr(torch._C, "_pytree"))
spec = pytree.tree_flatten([1, 2])[1]
print("spec type", type(spec), type(spec).__module__)
print("spec attrs", [a for a in dir(spec) if not a.startswith("__")][:20])
try:
    print("spec.type", spec.type)
except Exception as e:
    print("spec.type FAIL", type(e).__name__, e)

class MLP(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.net = torch.nn.Linear(8, 3)
    def forward(self, c, z):
        return self.net(torch.cat([c, z], dim=-1))

c = torch.randn(4,5); z = torch.randn(4,3)
m = MLP().eval()
try:
    ep = torch.export.export(m, (c, z), strict=True)
    print("strict export OK")
except Exception as e:
    print("strict export FAIL", type(e).__name__, str(e)[:300])
    print(traceback.format_exc()[-1500:])

ep = torch.export.export(m, (c, z), strict=False)
try:
    ep.run_decompositions({})
except Exception as e:
    print("=== run_decompositions full traceback (strict=False export) ===")
    print(traceback.format_exc()[-2500:])
