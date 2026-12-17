#!/usr/bin/env python
"""Throwaway before/after benchmark for the joint training + validation path.

Measures, under the real Run_H_kneeAmp resolved configuration:
  * train: wall time per optimizer step (random sampling, fixed steps)
  * validation: wall time of one `validate_joint` call

Usage:
  conda run -n cms python logs/cleanup/bench_pipeline.py --mode both \
      --steps 10 --batch-size 8192 --out logs/cleanup/bench_baseline.json

The script does NOT train a real run: it builds the model from the config,
loads the locked region arrays from the existing cache, and runs a bounded
number of steps on a throwaway optimizer. No file under outputs/ or data/ is
modified (the region cache is read-only here).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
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
import numpy as np  # noqa: E402

from cms_data import load_config  # noqa: E402
from joint_data import load_joint_regions, resolve_joint_config  # noqa: E402
from joint_model import (  # noqa: E402
    build_joint_autoencoder,
    freeze_mean_head,
    trainable_parameter_count,
)
from joint_trainer import train_joint_epoch, validate_joint  # noqa: E402
from joint_train_utils import _build_optimizer  # noqa: E402
from run_joint import build_loss_factories  # noqa: E402


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _time(fn, device: torch.device) -> tuple[float, object]:
    _sync(device)
    start = time.perf_counter()
    value = fn()
    _sync(device)
    return time.perf_counter() - start, value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/configs/otus/configs_joint/cms_Joint_runH_kneeAmp.yaml"
    )
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--mode", choices=("train", "validate", "both"), default="both")
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument(
        "--overrides",
        default=None,
        help="JSON dict merged into config['loss'] (timing attribution only)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__}")

    config = resolve_joint_config(load_config(args.config))
    config["seed"] = args.seed
    if args.overrides:
        import json as _json

        config.setdefault("loss", {}).update(_json.loads(args.overrides))
    # Seed before the model build so two invocations are comparable: the model
    # initialisation and the per-step noise draws otherwise differ run to run.
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    loaders = config.setdefault("loaders", {})
    loaders["epoch_definition"] = "fixed_steps"
    loaders["sampling"] = "random"
    loaders["train_batch_size"] = int(args.batch_size)
    loaders["min_events_per_update"] = 0
    loaders["validation_events"] = 4096
    loaders["validation_draws"] = 2
    loaders["validation_noise_multipliers"] = {"core": 0.0, "tail": 0.0}
    loaders.pop("validation_noise_budget", None)

    print("loading locked region arrays from cache ...", flush=True)
    t0 = time.perf_counter()
    region_arrays, cache_info, _, _ = load_joint_regions(
        config, num_samples=None, use_cache=True
    )
    load_seconds = time.perf_counter() - t0
    print(f"data load: {load_seconds:.2f} s", flush=True)

    model = build_joint_autoencoder(
        config["model"],
        region_arrays,
        float(config.get("muon_mass_gev", 0.1056583755)),
        config["model"].get("daughter_masses"),
    ).to(device)
    disable_mean_map = bool(config["model"].get("disable_mean_map", False))
    mean_mode = str(config["model"].get("mean_mode", "neural"))
    if disable_mean_map or mean_mode.startswith("structured"):
        model.mean_mode_all_components = mean_mode == "structured"
        freeze_mean_head(model)
    loss_factories = build_loss_factories(config, region_arrays)
    stage = next(stage for stage in config["stages"] if stage.get("enabled", True))
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = _build_optimizer(parameters, stage)
    print(
        f"parameters={trainable_parameter_count(model):,} "
        f"stage={stage['name']} batch={args.batch_size}",
        flush=True,
    )

    result: dict = {
        "config": str(args.config),
        "device": str(device),
        "torch": torch.__version__,
        "batch_size": int(args.batch_size),
        "steps": int(args.steps),
        "data_load_seconds": round(load_seconds, 3),
        "trainable_parameters": int(trainable_parameter_count(model)),
        "cache_hit": {
            name: bool(cache_info[name].get("hit")) for name in cache_info
        },
    }

    if args.mode in {"train", "both"}:
        loaders["steps_per_epoch"] = int(args.warmup_steps)
        train_joint_epoch(
            model,
            optimizer,
            region_arrays,
            loss_factories,
            config,
            stage,
            device=device,
            seed=args.seed,
        )
        loaders["steps_per_epoch"] = int(args.steps)
        seconds, train_metrics = _time(
            lambda: train_joint_epoch(
                model,
                optimizer,
                region_arrays,
                loss_factories,
                config,
                stage,
                device=device,
                seed=args.seed,
            ),
            device,
        )
        result["train"] = {
            "seconds": round(seconds, 4),
            "seconds_per_step": round(seconds / args.steps, 6),
            "loss": float(train_metrics.get("loss", 0.0)),
        }
        print(
            f"train: {seconds:.3f} s for {args.steps} steps "
            f"= {seconds / args.steps * 1000:.2f} ms/step",
            flush=True,
        )

    if args.mode in {"validate", "both"}:
        strides = 2
        times = []
        for run in range(strides):
            seconds, _ = _time(
                lambda: validate_joint(
                    model,
                    region_arrays,
                    loss_factories,
                    config,
                    device=device,
                    seed=args.seed + run,
                ),
                device,
            )
            times.append(seconds)
            print(f"validation run {run + 1}: {seconds:.3f} s", flush=True)
        result["validation"] = {
            "seconds_median": round(statistics.median(times), 4),
            "seconds_all": [round(value, 4) for value in times],
            "events": int(loaders["validation_events"]),
            "draws": int(loaders["validation_draws"]),
        }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
