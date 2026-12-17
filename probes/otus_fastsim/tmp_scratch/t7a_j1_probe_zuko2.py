
import torch, zuko
f = zuko.flows.NSF(3, context=5, transforms=4, hidden_features=(128,128,128), randperm=True)
print("flow type", type(f))
print("has transform attr", hasattr(f, "transform"), type(f.transform))
t = f.transform
print([n for n in dir(t) if not n.startswith("_")])
inner = getattr(t, "transform", None)
print("inner", type(inner), inner)
if inner is not None:
    print("bound", getattr(inner, "bound", None), "bins", getattr(inner, "bins", None))
print("sig", __import__("inspect").signature(zuko.flows.NSF.__init__))
print("n params", sum(p.numel() for p in f.parameters()))
