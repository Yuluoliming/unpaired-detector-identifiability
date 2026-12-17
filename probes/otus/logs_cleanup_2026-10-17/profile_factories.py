#!/usr/bin/env python
"""Throwaway profile of build_loss_factories (the measured eval bottleneck)."""

from __future__ import annotations

import cProfile
import pstats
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

from cms_data import load_config  # noqa: E402
from joint_data import load_joint_regions, resolve_joint_config  # noqa: E402
from run_joint import build_loss_factories  # noqa: E402


def main() -> int:
    config = resolve_joint_config(
        load_config(REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/configs/otus/configs_joint/cms_Joint_runH_kneeAmp.yaml")
    )
    t0 = time.perf_counter()
    region_arrays, _, _, _ = load_joint_regions(config, num_samples=None, use_cache=True)
    print(f"data load: {time.perf_counter() - t0:.2f} s")

    for run in range(2):
        started = time.perf_counter()
        with cProfile.Profile() as prof:
            factories = build_loss_factories(config, region_arrays)
        elapsed = time.perf_counter() - started
        print(f"\nbuild_loss_factories run {run + 1}: {elapsed:.2f} s")
        if run == 0:
            stats = pstats.Stats(prof).sort_stats("cumtime")
            stats.print_stats(18)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
