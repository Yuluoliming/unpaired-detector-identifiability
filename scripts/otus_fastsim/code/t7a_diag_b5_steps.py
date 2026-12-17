# -*- coding: utf-8 -*-
"""Second B5 diagnostic: loss/gradient trajectory in the first steps."""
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
from otus_fastsim.models.b5_refine import B5Refine, median_pairwise_distance, mmd2_multibandwidth
import t7a_b5_train as tr


def val_mmd(model, cells, val_z, val_bw, device):
    model.eval()
    vals = []
    with torch.no_grad():
        for cid in range(tr.N_D4_CELLS):
            cell = cells[cid]
            residuals = torch.from_numpy(cell["res"]).to(device)
            pt = torch.from_numpy(cell["pt"]).to(device)
            eta = torch.from_numpy(cell["eta"]).to(device)
            phi = torch.from_numpy(cell["phi"]).to(device)
            q = torch.from_numpy(cell["q"]).to(device)
            z = val_z[cid].to(device)
            res, _ = model.base.sample_residuals(q, pt, eta, phi, z)
            cond = model.condition(q, pt, eta, phi)
            delta = model.delta_r(res, cond)
            mod = torch.stack([res[:, 0] + delta, res[:, 1], res[:, 2]], dim=1)
            vals.append(float(tr._mmd2_gaussian(residuals, mod, val_bw[cid].to(device))))
    return float(np.mean(vals))


def main():
    torch.manual_seed(20261106)
    device = torch.device("cuda")
    train_cells, _, cstats = tr.load_split(0)
    val_cells, _, _ = tr.load_split(1, subsample_cap=4096)
    base = B0eEmpirical.from_artifacts()
    model = B5Refine(base, cstats["mean"], cstats["std"], b0e_table_sha256=str(base.table_summary.get("sha256", ""))).to(device)
    model.base.eval()
    train_data = {c: tr._to_device(train_cells[c], device) for c in range(tr.N_D4_CELLS)}
    val_z, val_bw = tr.build_val_auxiliary(val_cells, device)
    print("val MMD at init (delta=0):", val_mmd(model, val_cells, val_z, val_bw, device), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    gen = torch.Generator(device="cpu").manual_seed(20261106)
    rng = np.random.default_rng(20261106)
    model.train(); model.base.eval()
    cell_ids = rng.permutation(tr.N_D4_CELLS)[:6]
    step = 0
    for cid in cell_ids:
        residuals, pt, eta, phi, q = train_data[int(cid)]
        n = residuals.shape[0]
        perm = torch.from_numpy(rng.permutation(n)).to(device)
        for start in range(0, n, 2048):
            if step >= 600:
                break
            sel = perm[start:start + 2048]
            if sel.numel() < 2:
                continue
            br = residuals[sel]; bp = pt[sel]; be = eta[sel]; bph = phi[sel]; bq = q[sel]
            nb = int(sel.numel())
            z = torch.randn(nb, 3, generator=gen, dtype=torch.float32).to(device)
            with torch.no_grad():
                bres, _ = model.base.sample_residuals(bq, bp, be, bph, z)
            cond = model.condition(bq, bp, be, bph)
            delta = model.delta_r(bres, cond)
            mod = torch.stack([bres[:, 0] + delta, bres[:, 1], bres[:, 2]], dim=1)
            bw = median_pairwise_distance(bres)
            loss, vals = mmd2_multibandwidth(bres, mod, [bw * 0.5, bw, bw * 2.0])
            reg = delta.pow(2).mean()
            total = loss + 1e-3 * reg
            opt.zero_grad(set_to_none=True)
            total.backward()
            gn = float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.mlp.parameters())))
            opt.step()
            if step % 25 == 0 or step < 5:
                print("step %4d loss %.3e mmd %.3e bw %.4f delta_absmax %.3e delta_rms %.3e gradnorm %.2e vals %s" % (
                    step, float(total), float(loss), float(bw), float(delta.abs().max()), float(delta.pow(2).mean().sqrt()), gn,
                    [round(float(v), 6) for v in vals]), flush=True)
            step += 1
        if step >= 600:
            break
    print("val MMD after %d steps: %.6e" % (step, val_mmd(model, val_cells, val_z, val_bw, device)))


if __name__ == "__main__":
    main()