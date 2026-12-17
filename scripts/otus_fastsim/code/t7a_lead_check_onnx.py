"""Lead-side ONNX/torch consistency check for the B0 / B0phi / B0e baselines (T7a J7)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

from otus_fastsim.adapters import OnnxAdapter, TorchAdapter  # noqa: E402
from otus_fastsim.models.b0_gauss import B0Gauss  # noqa: E402
from otus_fastsim.models.b0e_empirical import B0eEmpirical  # noqa: E402
from otus_fastsim.models.b0phi_gauss import B0phiGauss  # noqa: E402

ART = Path(r"D:\otus_program_data\otus_fastsim\artifacts")
N = 200_000
rng = np.random.default_rng(20261106)
q = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), size=N)).astype(np.float32)
eta = rng.uniform(-2.4, 2.4, size=N).astype(np.float32)
phi = rng.uniform(-np.pi, np.pi, size=N).astype(np.float32)
z = rng.standard_normal((N, 3)).astype(np.float32)
gen = {"q": q, "pt": pt, "eta": eta, "phi": phi}

specs = {
    "B0": (B0Gauss.from_params_json(ART / "b0_gauss_params_v1.json"), ART / "b0_gauss_io_v1.onnx"),
    "B0phi": (B0phiGauss.from_params_json(ART / "b0phi_params_v1.json"), ART / "b0phi_gauss_io_v1.onnx"),
    "B0e": (B0eEmpirical.from_artifacts(ART / "b0e_quantiles_v1.npz", ART / "b0e_quantiles_v1.json"), ART / "b0e_empirical_io_v1.onnx"),
}

out = {}
for name, (model, onnx_path) in specs.items():
    torch_ad = TorchAdapter(name + "/torch", model)
    ort_ad = OnnxAdapter(name + "/onnx", onnx_path)
    a = torch_ad.forward(gen, z)
    b = ort_ad.forward(gen, z)
    entry = {"onnx": str(onnx_path.relative_to(ROOT / "repo")), "n_rows": N}
    for key in ("pt_reco", "eta_reco", "phi_reco"):
        diff = np.abs(np.asarray(a[key], dtype=np.float64) - np.asarray(b[key], dtype=np.float64))
        entry[key] = {"max_abs_diff": float(diff.max()), "mean_abs_diff": float(diff.mean())}
    entry["q_reco_equal"] = bool(np.array_equal(a["q_reco"], b["q_reco"]))
    entry["flags_equal"] = bool(np.array_equal(a["flags"], b["flags"]))
    out[name] = entry
    print(name, json.dumps(entry, indent=1)[:600], flush=True)

out["z_seed"] = 20261106
out["inputs"] = "uniform: q in {-1,+1}, pt log-uniform [3.5,200), eta uniform [-2.4,2.4), phi uniform [-pi,pi)"
target = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7a" / "J7_lead_onnx_consistency.json"
target.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("wrote", target)
