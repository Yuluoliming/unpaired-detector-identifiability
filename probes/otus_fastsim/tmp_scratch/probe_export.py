import inspect, os, sys, json
import numpy as np, torch
print("torch", torch.__version__)
sig = inspect.signature(torch.onnx.export)
print("export params:", list(sig.parameters)[:12], "... dynamo default:", sig.parameters.get("dynamo"))
from otus_fastsim.models.stub_gauss import StubGauss
m = StubGauss()
m.eval()
print("cells", m.med.shape, "eta_edges", m.eta_edges.tolist())
n = 5
q = torch.tensor([1, -1, 1, -1, 1], dtype=torch.int8)
pt = torch.tensor([3.6, 10.0, 50.0, 199.0, 7.0], dtype=torch.float32)
eta = torch.tensor([0.1, 0.7, 1.5, -2.3, 0.0], dtype=torch.float32)
phi = torch.tensor([0.0, 1.0, -3.14159, 3.1415927, 6.5], dtype=torch.float32)
z = torch.zeros((n, 3), dtype=torch.float32)
with torch.no_grad():
    ref = m(q, pt, eta, phi, z)
print({k: (v.dtype, v.shape, v.tolist()) for k, v in ref.items()})
for dynamo in (False, True):
    out = f"tmp/probe_{dynamo}.onnx"
    try:
        torch.onnx.export(m, (q, pt, eta, phi, z), out, input_names=["q","pt","eta","phi","z"],
                          output_names=["pt_reco","eta_reco","phi_reco","q_reco","flags"],
                          opset_version=17, dynamic_axes={k: {0: "n"} for k in ["q","pt","eta","phi","z","pt_reco","eta_reco","phi_reco","q_reco","flags"]},
                          dynamo=dynamo)
        print("export dynamo=%s OK -> %s bytes" % (dynamo, os.path.getsize(out)))
        import onnx, onnxruntime as ort
        model = onnx.load(out)
        print("  opset", [ (o.domain, o.version) for o in model.opset_import], "ir", model.ir_version)
        print("  inputs", [(i.name, i.type.tensor_type.elem_type) for i in model.graph.input])
        print("  outputs", [(o.name, o.type.tensor_type.elem_type) for o in model.graph.output])
        sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
        feed = {"q": q.numpy(), "pt": pt.numpy(), "eta": eta.numpy(), "phi": phi.numpy(), "z": z.numpy()}
        got = sess.run(None, feed)
        names = [o.name for o in sess.get_outputs()]
        diffs = {}
        for name, val in zip(names, got):
            t = ref[name].numpy()
            if name == "pt_reco":
                diffs[name] = float(np.max(np.abs(val.astype(np.float64) - t) / np.maximum(np.abs(t), 1e-12)))
            elif name in ("q_reco", "flags"):
                diffs[name] = int(np.max(np.abs(val.astype(np.int64) - t.astype(np.int64))))
            else:
                diffs[name] = float(np.max(np.abs(val - t)))
        print("  parity:", diffs)
    except Exception as exc:
        print("export dynamo=%s FAILED: %s: %s" % (dynamo, type(exc).__name__, exc))
