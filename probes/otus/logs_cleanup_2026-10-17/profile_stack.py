#!/usr/bin/env python
"""Throwaway stack-attribution profiler for one joint training step."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for directory in (
    REPO_ROOT,
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

from cms_data import load_config  # noqa: E402
from joint_data import load_joint_regions, resolve_joint_config  # noqa: E402
from joint_model import build_joint_autoencoder, freeze_mean_head  # noqa: E402
from joint_trainer import train_joint_epoch  # noqa: E402
from joint_train_utils import _build_optimizer  # noqa: E402
from run_joint import build_loss_factories  # noqa: E402


def main() -> int:
    batch = 8192
    steps = 2
    device = torch.device("cuda")
    config = resolve_joint_config(
        load_config(REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/configs/otus/configs_joint/cms_Joint_runH_kneeAmp.yaml")
    )
    config["seed"] = 1701
    loaders = config.setdefault("loaders", {})
    loaders.update(
        {
            "epoch_definition": "fixed_steps",
            "sampling": "random",
            "train_batch_size": batch,
            "min_events_per_update": 0,
        }
    )
    region_arrays, _, _, _ = load_joint_regions(config, num_samples=None, use_cache=True)
    model = build_joint_autoencoder(
        config["model"],
        region_arrays,
        float(config.get("muon_mass_gev", 0.1056583755)),
        config["model"].get("daughter_masses"),
    ).to(device)
    if config["model"].get("disable_mean_map"):
        freeze_mean_head(model)
    factories = build_loss_factories(config, region_arrays)
    stage = next(s for s in config["stages"] if s.get("enabled", True))
    optimizer = _build_optimizer(
        [p for p in model.parameters() if p.requires_grad], stage
    )
    loaders["steps_per_epoch"] = 1
    train_joint_epoch(
        model, optimizer, region_arrays, factories, config, stage,
        device=device, seed=1701,
    )
    loaders["steps_per_epoch"] = steps
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
    ) as prof:
        train_joint_epoch(
            model, optimizer, region_arrays, factories, config, stage,
            device=device, seed=1701,
        )

    rows = prof.key_averages(group_by_stack_n=8)
    print("\n=== CPU self time grouped by call stack (top 14) ===")
    selected = sorted(rows, key=lambda r: r.self_cpu_time_total, reverse=True)[:14]
    for row in selected:
        print(f"\n--- {row.key}: cpu={row.self_cpu_time_total/1000:.1f}ms calls={row.count}")
        stack = (row.stack or "").strip().splitlines()
        for line in stack[-8:]:
            print("   " + line.strip())

    print("\n=== op call counts (top 12) ===")
    counts = sorted(rows, key=lambda r: r.count, reverse=True)[:12]
    for row in counts:
        print(f"{row.key}: {row.count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
