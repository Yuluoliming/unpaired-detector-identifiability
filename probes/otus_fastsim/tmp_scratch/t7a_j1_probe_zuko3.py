
import zuko
f = zuko.flows.NSF(3, context=5, transforms=4, hidden_features=(128,128,128), randperm=True)
lt = f.transform
print("lazy type", type(lt), "n transforms", len(lt.transforms))
m0 = lt.transforms[0]
print("t0", type(m0))
print([n for n in dir(m0) if not n.startswith("_") and n not in ("T_destination",)])
for nm in ("transform", "univariate", "autoregressive", "network", "base"):
    obj = getattr(m0, nm, None)
    print(nm, type(obj), obj if not hasattr(obj, "parameters") else "module")
