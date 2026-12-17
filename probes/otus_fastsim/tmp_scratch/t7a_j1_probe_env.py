
import sys, platform, json

print("python", sys.version.split()[0])
print("platform", platform.platform())
mods = {}
for name in ["torch", "numpy", "scipy", "zuko", "onnx", "onnxruntime", "onnxscript", "pytest"]:
    try:
        m = __import__(name)
        mods[name] = getattr(m, "__version__", "?")
    except Exception as e:
        mods[name] = "MISSING: %r" % (e,)
for k, v in mods.items():
    print(k, v)

import torch
print("torch.cuda.is_available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    print("capability", torch.cuda.get_device_capability(0))
try:
    import onnxruntime as ort
    print("ort providers", ort.get_available_providers())
    print("ort version", ort.__version__)
except Exception as e:
    print("ort err", repr(e))
print("cwd", __import__("os").getcwd())
