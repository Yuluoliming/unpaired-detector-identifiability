
import os, sys
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
from pathlib import Path
import torch
lib = Path(torch.__file__).resolve().parent / "lib"
os.add_dll_directory(str(lib)); os.environ["PATH"] = str(lib) + os.pathsep + os.environ["PATH"]
import numpy as np
import onnx
import onnxruntime as ort

path = r"D:\otus_program_data\otus_fastsim\artifacts\t7a_j1\F1_euler32_legacy.onnx"
m = onnx.load(path)
print("ops", sorted({n.op_type for n in m.graph.node}))
cons = [n for n in m.graph.node if n.op_type == "ConstantOfShape"]
print("n ConstantOfShape", len(cons))
inits = {i.name: onnx.numpy_helper.to_array(i) for i in m.graph.initializer}
for n in cons[:6]:
    src = n.input[0]
    print("COS", n.name, "input", src, "producer", next((p.op_type for p in m.graph.node if n.name in p.output), None))
    for p in m.graph.node:
        if src in p.output:
            print("   produced by", p.op_type, p.name, "inputs", list(p.input))
            for ii in p.input:
                if ii in inits:
                    print("      init", ii, inits[ii])
print("providers", ort.get_available_providers())

def run(batch):
    rng = np.random.default_rng(20261106)
    c = rng.standard_normal((batch, 5)).astype(np.float32)
    z = rng.standard_normal((batch, 3)).astype(np.float32)
    so = ort.SessionOptions()
    sess = ort.InferenceSession(path, so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    got = sess.get_providers()
    try:
        out = sess.run(None, {"c": c, "z": z})[0]
        print("batch", batch, "ok", got, out.shape, float(np.abs(out).max()))
    except Exception as exc:
        print("batch", batch, "FAIL", type(exc).__name__, str(exc)[:300], "providers", got)

for b in (8, 4096, 100000, 1000000):
    run(b)
