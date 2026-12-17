#!/usr/bin/env python
"""Throwaway torch profiler for one joint training step (Run_H_kneeAmp setup)."""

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
from joint_model import (  # noqa: E402
    build_joint_autoencoder,
    freeze_mean_head,
    trainable_parameter_count,
)
from joint_trainer import train_joint_epoch  # noqa: E402
from joint_train_utils import _build_optimizer  # noqa: E402
from run_joint import build_loss_factories  # noqa: E402


def main() -> int:
    batch = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    if config["model"].get("disable_mean_map") or str(
        config["model"].get("mean_mode", "neural")
    ).startswith("structured"):
        model.mean_mode_all_components = (
            str(config["model"].get("mean_mode", "neural")) == "structured"
        )
        freeze_mean_head(model)
    factories = build_loss_factories(config, region_arrays)
    stage = next(s for s in config["stages"] if s.get("enabled", True))
    optimizer = _build_optimizer(
        [p for p in model.parameters() if p.requires_grad], stage
    )
    loaders["steps_per_epoch"] = steps

    # warmup outside the profiler
    loaders["steps_per_epoch"] = 2
    train_joint_epoch(
        model, optimizer, region_arrays, factories, config, stage,
        device=device, seed=1701,
    )
    loaders["steps_per_epoch"] = steps

    print(f"batch={batch} steps={steps} params={trainable_parameter_count(model):,}")
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=False,
        with_stack=False,
    ) as prof:
        train_joint_epoch(
            model, optimizer, region_arrays, factories, config, stage,
            device=device, seed=1701,
        )

    print("\n=== top CUDA self time ===")
    print(
        prof.key_averages().table(
            sort_by="self_cuda_time_total", row_limit=18
        )
    )
    print("\n=== top CPU self time ===")
    print(
        prof.key_averages().table(
            sort_by="self_cpu_time_total", row_limit=18
        )
    )
    total = prof.key_averages()
    sync_cpu = sum(
        row.self_cpu_time_total
        for row in total
        if row.key
        in {
            "cudaDeviceSynchronize",
            "cudaStreamSynchronize",
            "cudaMemcpyAsync",
            "cudaMemcpy",
            "_to_copy",
            "empty_strided_cuda",
            "copy_",
        }
    )
    print(f"\nCPU time in sync/copy-like ops: {sync_cpu / 1e6:.3f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
