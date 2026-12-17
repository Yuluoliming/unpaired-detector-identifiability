
import inspect, json
import torch, zuko
from zuko.flows import NSF, Flow

print("zuko", zuko.__version__, "torch", torch.__version__)
print("NSF sig:", inspect.signature(NSF.__init__))
print("Flow sig:", inspect.signature(Flow.__init__))

import zuko.transforms as T
names = [n for n in dir(T) if "Spline" in n or "RQS" in n or "Monotonic" in n]
print("transform names:", names)
for n in names:
    obj = getattr(T, n)
    try:
        print(n, inspect.signature(obj.__init__))
    except Exception as e:
        print(n, "sig-err", repr(e))

f = NSF(features=3, context=5, bins=8, transforms=4,
        hidden_features=(128, 128, 128), randperm=True)
print("flow type", type(f))
print("flow attrs", [a for a in dir(f) if not a.startswith("_")])

c = torch.randn(7, 5)
d = f(c)
print("dist", type(d))
t = f.transform(c)
print("transform", type(t))
z = torch.randn(7, 3)
r = t.inv(z)
print("r", r.shape, r[:2])
z2 = t(r)
print("roundtrip max", float((z2 - z).abs().max()))
print("logprob", d.log_prob(r)[:3])

# check module-ness of inv
print("has inv attr on t:", hasattr(t, "inv"), type(t.inv))

# check bound param default in transform
for m in f.modules():
    pass
print("params", sum(p.numel() for p in f.parameters()))
