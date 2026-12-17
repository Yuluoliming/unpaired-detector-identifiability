#!/usr/bin/env python
"""Verify the real-data loss-statistics cache: exactness + speedup."""

from __future__ import annotations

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

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cms_data import load_config  # noqa: E402
from joint_data import load_joint_regions, resolve_joint_config  # noqa: E402
from loss import _STATS_NUMPY_KEYS, _STATS_TORCH_KEYS, CmsJpsiDoubleMuonLossFactory  # noqa: E402
from run_joint import _loss_stats_cache_dir, build_loss_factories  # noqa: E402


def main() -> int:
    config = resolve_joint_config(
        load_config(REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/configs/otus/configs_joint/cms_Joint_runH_kneeAmp.yaml")
    )
    region_arrays, _, _, _ = load_joint_regions(config, num_samples=None, use_cache=True)
    cache_dir = _loss_stats_cache_dir(config)
    print(f"stats cache dir: {cache_dir}")
    for existing in cache_dir.glob("*.npz"):
        existing.unlink()  # start from a measured miss

    started = time.perf_counter()
    factories_1 = build_loss_factories(config, region_arrays)
    miss_seconds = time.perf_counter() - started
    started = time.perf_counter()
    factories_2 = build_loss_factories(config, region_arrays)
    hit_seconds = time.perf_counter() - started
    print(f"build_loss_factories miss: {miss_seconds:.2f} s")
    print(f"build_loss_factories hit:  {hit_seconds:.2f} s")
    print(
        "cache hits: "
        + ", ".join(
            f"{region}.{space}={getattr(factories_2[region], space + '_space').stats_cache_hit}"
            for region in config["region_order"]
            for space in ("x", "z")
        )
    )

    # Fresh (uncached) build for exact parity: rebuild each factory with the
    # cache disabled and compare every stored statistic.
    mismatches = []
    for region in config["region_order"]:
        loss_config = config["loss"]
        region_loss = config["regions"][region].get("loss", {})
        merged = dict(loss_config)
        merged.update(region_loss)
        fresh = CmsJpsiDoubleMuonLossFactory(
            region_arrays[region]["x_train"],
            region_arrays[region]["z_train"],
            merged,
            daughter_masses=config["model"].get("daughter_masses"),
        )
        cached = factories_2[region]
        for space in ("x", "z"):
            for key in (*_STATS_NUMPY_KEYS, *_STATS_TORCH_KEYS):
                a = getattr(getattr(fresh, space + "_space"), key)
                b = getattr(getattr(cached, space + "_space"), key)
                if torch.is_tensor(a):
                    same = torch.equal(a, b)
                else:
                    same = np.array_equal(np.asarray(a), np.asarray(b))
                if not same:
                    mismatches.append(f"{region}.{space}.{key}")
    print(f"statistics mismatches vs fresh computation: {mismatches or 'none'}")
    print(
        f"speedup: {miss_seconds:.2f} s -> {hit_seconds:.2f} s "
        f"({miss_seconds / max(hit_seconds, 1e-9):.1f}x)"
    )
    return 0 if not mismatches else 1


if __name__ == "__main__":
    raise SystemExit(main())
