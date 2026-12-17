# -*- coding: utf-8 -*-
"""Diagnose the B5 validation MMD^2 level (one-off, T7a J7)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent / "repo"
for _p in (str(REPO_ROOT / "src"), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from otus_fastsim.models.b0e_empirical import B0eEmpirical
from otus_fastsim.models.b5_refine import median_pairwise_distance, _mmd2_gaussian
import t7a_b5_train as tr


def stats(x):
    q16, q50, q84 = np.percentile(x, [16, 50, 84])
    return dict(med=float(q50), sigma68=float(0.5 * (q84 - q16)), std=float(np.std(x)))


def main():
    torch.manual_seed(20261106)
    cells, stat, cstats = tr.load_split(1, subsample_cap=4096)
    base = B0eEmpirical.from_artifacts()
    rows = []
    for cid in range(tr.N_D4_CELLS):
        cell = cells[cid]
        truth = torch.from_numpy(cell["res"])
        q = torch.from_numpy(cell["q"]).long()
        pt = torch.from_numpy(cell["pt"])
        eta = torch.from_numpy(cell["eta"])
        phi = torch.from_numpy(cell["phi"])
        gen = torch.Generator(device="cpu").manual_seed(20261106 + 100000 + cid)
        z = torch.randn(cell["n_used"], 3, generator=gen, dtype=torch.float32)
        with torch.no_grad():
            model_res, idx = base.sample_residuals(q, pt, eta, phi, z)
        bw = median_pairwise_distance(truth)
        mmd3 = float(_mmd2_gaussian(truth, model_res, bw))
        # null: split truth in half
        n = truth.shape[0] // 2
        bw_half = median_pairwise_distance(truth[:n])
        mmd_null = float(_mmd2_gaussian(truth[:n], truth[n:2 * n], bw_half))
        # 1-D r_k only MMD
        mmd_rk = float(_mmd2_gaussian(truth[:, 0:1], model_res[:, 0:1], median_pairwise_distance(truth[:, 0:1])))
        st_truth = stats(cell["res"][:, 0])
        st_model = stats(model_res[:, 0].numpy())
        rows.append(dict(
            cell=cid, n=int(cell["n_used"]), bw=float(bw),
            mmd3=mmd3, mmd_null=mmd_null, mmd_rk=mmd_rk,
            truth=st_truth, model=st_model,
            idx_min=int(idx.min()), idx_max=int(idx.max()),
            d_eta_truth=float(np.median(cell["res"][:, 1])),
            d_eta_model=float(torch.median(model_res[:, 1])),
            d_phi_truth=float(np.median(cell["res"][:, 2])),
            d_phi_model=float(torch.median(model_res[:, 2])),
        ))
    import json
    print(json.dumps(rows, indent=1))
    print("mean mmd3", np.mean([r["mmd3"] for r in rows]))
    print("mean mmd_null", np.mean([r["mmd_null"] for r in rows]))
    print("mean mmd_rk", np.mean([r["mmd_rk"] for r in rows]))
    print("mean |med_truth - med_model|/sigma_truth",
          np.mean([abs(r["truth"]["med"] - r["model"]["med"]) / r["truth"]["sigma68"] for r in rows]))
    print("mean sigma ratio", np.mean([r["model"]["sigma68"] / r["truth"]["sigma68"] for r in rows]))


if __name__ == "__main__":
    main()