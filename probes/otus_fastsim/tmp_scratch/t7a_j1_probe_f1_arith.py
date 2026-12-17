
import os, sys, time
from pathlib import Path
import torch
lib = Path(torch.__file__).resolve().parent / "lib"
os.add_dll_directory(str(lib)); os.environ["PATH"] = str(lib) + os.pathsep + os.environ["PATH"]
import numpy as np
import onnxruntime as ort
import torch.nn as nn
import onnx

torch.manual_seed(20261106)

class CFM(nn.Module):
    def __init__(self, hidden=4, width=256, sampler="euler", steps=32, t_mode="new_full"):
        super().__init__()
        layers = [nn.Linear(9, width), nn.SiLU()]
        for _ in range(hidden - 1):
            layers += [nn.Linear(width, width), nn.SiLU()]
        layers += [nn.Linear(width, 3)]
        self.v = nn.Sequential(*layers)
        self.sampler = sampler
        self.steps = steps
        self.t_mode = t_mode

    def _velocity(self, r, t, c):
        return self.v(torch.cat([r, t, c], dim=-1))

    def _tvec(self, r, t):
        if self.t_mode == "new_full":
            return r.new_full((r.shape[0], 1), t)
        return r[..., :1] * 0.0 + t

    def forward(self, c, z):
        r = z
        n = self.steps
        h = 1.0 / n
        for i in range(n):
            t = i * h
            tt = self._tvec(r, t)
            if self.sampler == "euler":
                r = r + h * self._velocity(r, tt, c)
            else:
                k1 = self._velocity(r, tt, c)
                k2 = self._velocity(r + 0.5 * h * k1, self._tvec(r, t + 0.5 * h), c)
                r = r + h * k2
        return r

out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\t7a_j1_onnx_probe\F1_euler32_arith.onnx")
out.parent.mkdir(parents=True, exist_ok=True)
c = torch.randn(4, 5); z = torch.randn(4, 3)
m = CFM(t_mode="arith").eval()
with torch.no_grad():
    torch.onnx.export(m, (c, z), str(out), opset_version=21, dynamo=False,
                      input_names=["c", "z"], output_names=["r"],
                      dynamic_axes={"c": {0: "batch"}, "z": {0: "batch"}, "r": {0: "batch"}})
print("exported", out, out.stat().st_size)
mm = onnx.load(str(out))
print("ops", sorted({n.op_type for n in mm.graph.node}), "n nodes", len(mm.graph.node))
for batch in (8, 4096, 100000):
    rng = np.random.default_rng(20261106)
    cc = rng.standard_normal((batch, 5)).astype(np.float32)
    zz = rng.standard_normal((batch, 3)).astype(np.float32)
    sess = ort.InferenceSession(str(out), providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    try:
        t0 = time.perf_counter()
        y = sess.run(None, {"c": cc, "z": zz})[0]
        print("batch", batch, "CUDA ok", sess.get_providers(), y.shape, "finite", bool(np.isfinite(y).all()), f"{time.perf_counter()-t0:.3f}s")
    except Exception as exc:
        print("batch", batch, "CUDA FAIL", type(exc).__name__, str(exc)[:200].replace(chr(10), " "))
