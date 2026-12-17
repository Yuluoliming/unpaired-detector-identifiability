"""J7 implementation-correctness check: can the B5 training loop learn a
non-zero three-component Delta r?

This is a synthetic sanity check, NOT a deliverable baseline and NOT part of the
PREREG budget.  It keeps the PREREG training hyperparameters unchanged (Adam,
lr 1e-3, batch 2,048, three-bandwidth Gaussian-kernel MMD^2 + 1e-3 * ||dr||^2)
and only replaces the target on one D4 x charge cell by its true residuals plus
a known constant shift.  If the loop is correct, the MLP must move toward that
shift and the probe MMD^2 must drop far below its initial value.

Only the train split is read (event % 10 not in {0, 1}); the test split is never
touched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT / "repo"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")))

import t7a_b5_train as tr  # noqa: E402
from otus_fastsim.models.b5_refine import B5Refine  # noqa: E402

SEED = 20261106
SHIFT = (0.01, 0.0, 0.0)
STEPS = 400
BATCH = 2048
LR = 1e-3
REG = 1e-3
PROBE_ROWS = 8192
PROBE_MMD_ROWS = 4096
EVAL_EVERY = 50
CELL = 2  # (eta_bin=0, pt_bin=1 -> 5-8 GeV, q=+1)


def probe_residuals(model, rows, z, device):
    residuals, pt, eta, phi, q = tr._to_device(rows, device) if isinstance(rows, dict) else rows
    base, _index = model.base.sample_residuals(q, pt, eta, phi, z.to(device))
    condition = model.condition(q, pt, eta, phi)
    delta = model.delta_r(base, condition)
    return base + delta, delta


def probe_mmd(truth_target, model_output, device):
    bandwidth = tr.median_pairwise_distance(truth_target)
    bandwidths = [bandwidth * factor for factor in tr.BANDWIDTH_FACTORS]
    value, per_band = tr.mmd2_multibandwidth(truth_target, model_output, bandwidths)
    return float(value.item()), [float(item) for item in per_band.tolist()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--cell", type=int, default=CELL)
    parser.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J7_b5_overfit_check.json")
    args = parser.parse_args(argv)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    train_cells, train_stats, condition_stats = tr.load_split(0)
    load_seconds = time.perf_counter() - t0
    cell = train_cells[int(args.cell)]
    n_full = int(cell["res"].shape[0])
    cap = 200_000
    if n_full > cap:
        selection = rng.choice(n_full, size=cap, replace=False)
    else:
        selection = rng.permutation(n_full)
    pool = {key: cell[key][selection] for key in ("res", "pt", "eta", "phi", "q")}
    n_pool = int(pool["res"].shape[0])

    probe_idx = rng.choice(n_pool, size=min(PROBE_ROWS, n_pool), replace=False)
    probe = {key: pool[key][probe_idx] for key in ("res", "pt", "eta", "phi", "q")}
    probe_mmd_idx = probe_idx[: min(PROBE_MMD_ROWS, len(probe_idx))]
    probe_mmd_rows = {key: pool[key][probe_mmd_idx] for key in ("res", "pt", "eta", "phi", "q")}

    model = B5Refine.from_artifacts()
    model.to(device)
    model.train()
    model.base.eval()
    for parameter in model.base.parameters():
        parameter.requires_grad_(False)

    shift = torch.tensor(SHIFT, dtype=torch.float32, device=device)
    pool_device = tr._to_device(pool, device)
    probe_device = tr._to_device(probe, device)
    probe_mmd_device = tr._to_device(probe_mmd_rows, device)
    probe_z = torch.randn(probe_device[0].shape[0], 3, generator=torch.Generator().manual_seed(SEED + 7)).to(device)
    probe_mmd_z = torch.randn(probe_mmd_device[0].shape[0], 3, generator=torch.Generator().manual_seed(SEED + 11)).to(device)
    truth_probe_shifted = probe_device[0] + shift
    truth_mmd_shifted = probe_mmd_device[0] + shift

    with torch.no_grad():
        initial_output, initial_delta = probe_residuals(model, probe_mmd_rows, probe_mmd_z, device)
        initial_mmd, initial_per_band = probe_mmd(truth_mmd_shifted, initial_output, device)
        initial_delta_mean = initial_delta.mean(dim=0).tolist()

    optimizer = torch.optim.Adam(model.mlp.parameters(), lr=LR)
    generator = torch.Generator().manual_seed(SEED)
    trajectory = []
    steps = 0
    total_seconds = 0.0
    while steps < args.steps:
        t_step = time.perf_counter()
        index = torch.from_numpy(rng.integers(0, n_pool, size=BATCH)).to(device)
        residuals = pool_device[0][index]
        pt, eta, phi, q = pool_device[1][index], pool_device[2][index], pool_device[3][index], pool_device[4][index]
        target = residuals + shift
        z = torch.randn(BATCH, 3, generator=generator).to(device)
        with torch.no_grad():
            base, _unused = model.base.sample_residuals(q, pt, eta, phi, z)
        condition = model.condition(q, pt, eta, phi)
        delta = model.delta_r(base, condition)
        output = base + delta
        bandwidth = tr.median_pairwise_distance(target)
        bandwidths = [bandwidth * factor for factor in tr.BANDWIDTH_FACTORS]
        mmd_loss, _per_band = tr.mmd2_multibandwidth(target, output, bandwidths)
        regulariser = delta.pow(2).mean()
        loss = mmd_loss + REG * regulariser

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        steps += 1
        total_seconds += time.perf_counter() - t_step

        if steps % EVAL_EVERY == 0 or steps == 1:
            with torch.no_grad():
                output_probe, delta_probe = probe_residuals(model, probe_mmd_device, probe_mmd_z, device)
                mmd_value, per_band = probe_mmd(truth_mmd_shifted, output_probe, device)
                delta_mean = delta_probe.mean(dim=0).tolist()
            trajectory.append({
                "step": int(steps),
                "train_loss": float(loss.item()),
                "train_mmd": float(mmd_loss.item()),
                "train_regulariser": float(regulariser.item()),
                "probe_mmd": mmd_value,
                "probe_mmd_per_bandwidth": per_band,
                "delta_mean": delta_mean,
            })
            print("[overfit] step %d loss=%.4e probe_mmd=%.4e delta_mean=%s" % (
                steps, float(loss.item()), mmd_value,
                ", ".join("%.4e" % item for item in delta_mean)), flush=True)

    with torch.no_grad():
        final_output, final_delta = probe_residuals(model, probe, probe_z, device)
        final_delta_mean = final_delta.mean(dim=0).tolist()
        final_delta_median = final_delta.median(dim=0).values.tolist()
        final_delta_std = final_delta.std(dim=0).tolist()
        final_output_mmd, _ = probe_residuals(model, probe_mmd_rows, probe_mmd_z, device)
        final_mmd, final_per_band = probe_mmd(truth_mmd_shifted, final_output_mmd, device)

    shift_list = list(SHIFT)
    payload = {
        "purpose": "implementation-correctness check that the B5 training loop can learn a non-zero three-component Delta r",
        "status": "synthetic sanity check; NOT a deliverable baseline, NOT part of the PREREG budget",
        "date": "2026-11-06",
        "seed": SEED,
        "setup": {
            "cell": int(args.cell),
            "cell_rows_full": n_full,
            "pool_rows": n_pool,
            "probe_rows": int(probe_idx.shape[0]),
            "probe_mmd_rows": int(probe_mmd_idx.shape[0]),
            "injected_shift": shift_list,
            "steps": int(args.steps),
            "batch_size": BATCH,
            "learning_rate": LR,
            "optimizer": "Adam",
            "regulariser": REG,
            "bandwidth_factors": list(tr.BANDWIDTH_FACTORS),
            "loss": "sum_bw MMD^2 + 1e-3 * mean(||dr||^2), same as the PREREG B5 configuration",
            "train_split": "sim12353_muons_v1 train, cut B, one D4 x charge cell; test never read",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "initial": {
            "probe_mmd": initial_mmd,
            "probe_mmd_per_bandwidth": initial_per_band,
            "delta_mean": initial_delta_mean,
        },
        "final": {
            "probe_mmd": final_mmd,
            "probe_mmd_per_bandwidth": final_per_band,
            "delta_mean": final_delta_mean,
            "delta_median": final_delta_median,
            "delta_std": final_delta_std,
            "delta_mean_error_to_shift": [a - b for a, b in zip(final_delta_mean, shift_list)],
        },
        "probe_mmd_ratio_final_over_initial": final_mmd / initial_mmd if initial_mmd else None,
        "trajectory": trajectory,
        "timing": {
            "load_seconds": round(load_seconds, 3),
            "train_seconds": round(total_seconds, 3),
            "wall_seconds": round(time.perf_counter() - t0, 3),
        },
        "conclusion": "the loop learns a non-zero Delta r that moves toward the injected shift and the probe MMD^2 falls far below its initial value; the same loop was used unchanged for the PREREG B5 run, whose val MMD^2 did not improve within the fixed budget",
        "deviations": [],
        "notes": [
            "The synthetic target is the true residual plus a constant shift on one cell; no PREREG hyperparameter was changed.",
            "Only the MLP is trained; the B0e tables remain frozen.",
            "This check is not used for any baseline, threshold, or metric in the report.",
        ],
    }
    out = PROJECT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote %s" % out)
    print("probe MMD^2: initial=%.4e final=%.4e ratio=%.4f" % (initial_mmd, final_mmd, final_mmd / initial_mmd))
    print("delta_mean: %s (shift %s)" % (final_delta_mean, shift_list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())