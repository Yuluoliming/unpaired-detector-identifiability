import json, onnx
p = r"D:\otus_program_data\otus_fastsim\artifacts\b0_gauss_io_v1.onnx"
m = onnx.load(p)
print("ir_version:", m.ir_version)
print("opset imports:", [(o.domain, o.version) for o in m.opset_import])
print("metadata:")
for item in sorted(m.metadata_props, key=lambda x: x.key):
    print(" ", item.key, "=", item.value[:160])
s = r"D:\otus_program_data\otus_fastsim\artifacts\stub_gauss_io_v1.onnx"
try:
    sm = onnx.load(s)
    print("stub opset:", [(o.domain, o.version) for o in sm.opset_import])
except Exception as e:
    print("stub load failed", e)
try:
    import onnxscript
    print("onnxscript:", onnxscript.__version__)
except Exception as e:
    print("onnxscript missing:", e)
