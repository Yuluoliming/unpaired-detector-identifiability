
import torch, torch.nn as nn, traceback
from torch.utils import _pytree as pytree

print("torch file", torch.__file__)
print("torch version", torch.__version__)
print("LeafSpec", pytree.LeafSpec, "mro", pytree.LeafSpec.__mro__[:3])
print("has type attr:", hasattr(pytree.LeafSpec, "type"), getattr(pytree.LeafSpec, "type", "MISSING"))
print("pytree impl", getattr(pytree, "_pytree", "n/a"))

c = torch.randn(4, 5); z = torch.randn(4, 3)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 3))
    def forward(self, c, z):
        return self.net(torch.cat([c, z], dim=-1))

class MLPT(MLP):
    def forward(self, c, z):
        return (super().forward(c, z),)

class MLPL(MLP):
    def forward(self, c, z):
        return [super().forward(c, z)]

for cls in (MLP, MLPT, MLPL):
    m = cls().eval()
    print("---", cls.__name__)
    for strict in (True, False):
        try:
            ep = torch.export.export(m, (c, z), strict=strict)
            spec = ep.call_spec.out_spec
            print("  strict", strict, "out_spec", type(spec).__name__, "has .type:", hasattr(spec, "type"), getattr(spec, "type", "MISSING"))
            try:
                ep.run_decompositions({})
                print("  run_decompositions OK")
            except Exception as e:
                print("  run_decompositions FAIL", type(e).__name__, str(e)[:120])
        except Exception as e:
            print("  export strict", strict, "FAIL", type(e).__name__, str(e)[:200])
