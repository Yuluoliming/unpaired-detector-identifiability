
"""T7a J4 provenance check: reproduce T6 H4 mean-KS numbers exactly.

T6 sampled the B0 noise with torch.Generator().manual_seed(20261106).randn
(float32) over ALL val cut-B rows and scored model vs truth on those rows.
This script repeats that with the in-repo B0Gauss torch module and compares the
per-cell unweighted mean KS against the published T6 values
(0.01878759 / 0.02344101 / 0.02185148). Output: verify/T7a/J4_t6_repro.json
"""
from __future__ import annotations
import json, pathlib, sys, time
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1] / "repo"
ROOT = REPO.parent
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(ROOT / "code"))

from otus_fastsim import metrics  # noqa: E402
from t7a_j4_ks import ks_means, load_val, residuals_of  # noqa: E402

SEED = 20261106
PARAMS = REPO / "artifacts" / "b0_gauss_params_v1.json"
T6 = {"r_k": 0.01878759, "d_eta": 0.02344101, "d_phi": 0.02185148}
OUT = ROOT / "verify" / "T7a" / "J4_t6_repro.json"

def main():
    t0 = time.time()
    import torch
    from otus_fastsim.models.b0_gauss import from_params_json
    val, shards = load_val()
    cut = val["pass_dxy"] == 1
    n = int(cut.sum())
    g = torch.Generator(); g.manual_seed(SEED)
    z = torch.randn((n, 3), generator=g, dtype=torch.float32)
    q = torch.from_numpy(val["gen_charge"][cut].astype(np.int8))
    pt = torch.from_numpy(val["gen_pt"][cut].astype(np.float32))
    eta = torch.from_numpy(val["gen_eta"][cut].astype(np.float32))
    phi = torch.from_numpy(val["gen_phi"][cut].astype(np.float32))
    model = from_params_json(str(PARAMS)).float().eval()
    with torch.no_grad():
        out = model(q, pt, eta, phi, z)
    model_res = residuals_of(pt.numpy(), eta.numpy(), phi.numpy(),
                             out["pt_reco"].detach().cpu().numpy().astype(np.float64),
                             out["eta_reco"].detach().cpu().numpy().astype(np.float64),
                             out["phi_reco"].detach().cpu().numpy().astype(np.float64))
    truth_res = residuals_of(val["gen_pt"][cut], val["gen_eta"][cut], val["gen_phi"][cut],
                             val["reco_pt"][cut], val["reco_eta"][cut], val["reco_phi"][cut])
    cells = metrics.cell_index(pt.numpy(), eta.numpy(), q.numpy().astype(np.int64), metrics.GRID_D4)
    per_cell, means = ks_means(model_res, truth_res, cells, cells, metrics.GRID_D4)
    diff = {k: float(means[k] - T6[k]) for k in T6}
    payload = {
        "task": "J4 provenance: T6 H4 mean KS reproduction",
        "git_commit": None,
        "dataset": "sim12353_muons_v1", "split": "val", "cut": "B", "shards": shards,
        "n_val_rows": int(val["event"].size), "n_cut_b": n,
        "model": {"name": "b0_gauss (torch B0Gauss.from_params_json)", "params": str(PARAMS.relative_to(ROOT))},
        "z": {"generator": "torch.Generator().manual_seed(20261106)", "dtype": "float32", "shape": [n, 3]},
        "method": "per-cell scipy KS on full finite arrays, unweighted mean over 40 D4xcharge cells (metrics.ks_1d via code/t7a_j4_ks.py:ks_means)",
        "means": means, "t6_published": T6, "diff_vs_t6": diff,
        "per_cell": per_cell,
        "note": "Row set and z stream copied from code/t6_h4_eval.py:sample_model (torch.randn float32 on all cut-B rows).",
        "seconds": round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(json.dumps({"means": means, "diff_vs_t6": diff, "n": n, "seconds": payload["seconds"]}, indent=2))

main()
