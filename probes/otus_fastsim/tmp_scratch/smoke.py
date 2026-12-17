import json, warnings
import numpy as np

from otus_fastsim.export import export_model, read_metadata
from otus_fastsim import api

result = export_model()
print("exported", result.path)
print("opset", result.opset, "size", result.size_bytes, "sha256", result.sha256[:16])
print("parity", {k: f"{v:.3e}" for k, v in result.parity.items()})
meta = read_metadata(result.path)
print("meta keys", sorted(meta))
for key in ("schema_version", "model_id", "opset", "git_commit", "golden_values_dataset",
            "golden_values_sha256", "exported_at_utc", "n_cells"):
    print(" ", key, "=", meta.get(key))

q = np.array([1, -1, 1, 1, -1], dtype=np.int8)
pt = np.array([3.6, 10.0, 150.0, 3.0, 250.0], dtype=np.float32)
eta = np.array([0.2, 0.9, -1.6, 0.0, 2.5], dtype=np.float32)
phi = np.array([0.1, 2.0, -2.9, 3.1415927, 6.5], dtype=np.float32)

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    out = api.sample(q, pt, eta, phi, n_samples=3, seed=11)
print("shape", out.shape, "dtype ok", out.dtype == api.RESULT_DTYPE)
print("fields", out.dtype.names)
print("pt_reco", np.round(out["pt_reco"][:, 0], 5).tolist())
print("phi_reco", np.round(out["phi_reco"][:, 0], 5).tolist())
print("q_reco", out["q_reco"][:, 0].tolist(), "flags", out["flags"][:, 0].tolist())
print("warnings", [str(w.message)[:130] for w in caught])

a = api.sample(q, pt, eta, phi, n_samples=2, seed=5)
b = api.sample(q, pt, eta, phi, n_samples=2, seed=5)
c = api.sample(q, pt, eta, phi, n_samples=2, seed=6)
print("deterministic", bool(np.array_equal(a, b)), "seed changes output", not np.array_equal(a, c))

try:
    api.sample(q, pt, eta, phi, variant=1)
except Exception as exc:
    print("variant=1 ->", type(exc).__name__, str(exc)[:90])
try:
    api.sample(np.array([2]), np.array([10.0]), np.array([0.0]), np.array([0.0]))
except Exception as exc:
    print("charge=2 ->", type(exc).__name__, str(exc)[:90])
