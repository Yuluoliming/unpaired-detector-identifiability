"""Tests for the loss-statistics cache (2026-10-17 eval-speed work).

``build_loss_factories`` measured the full training split's feature statistics
on every construction (6.8 s on the locked Run H caches) even though eval tools
only need a few thousand validation events. The statistics are deterministic in
(train arrays, loss config), so they are content-addressed and cached. These
tests pin that a cache hit reproduces the computed statistics exactly, that a
corrupt cache degrades to a fresh computation, and that different data cannot
collide on one cache entry.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    REPO_ROOT,
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from loss import (  # noqa: E402
    _STATS_NUMPY_KEYS,
    _STATS_TORCH_KEYS,
    CmsJpsiDoubleMuonLossFactory,
)

MUON_MASSES = (0.1056583755, 0.1056583755)
LOSS_CONFIG = {
    "kind": "cms_jpsi_doublemuon_loss",
    "num_slices": 8,
    "pair_log_m_std_floor": 0.01,
}


def make_events(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pt1 = rng.uniform(3.0, 12.0, count)
    pt2 = rng.uniform(3.0, 12.0, count)
    phi1 = rng.uniform(-np.pi, np.pi, count)
    phi2 = phi1 + rng.uniform(0.2, 2.8, count)
    eta1 = rng.uniform(-1.2, 1.2, count)
    eta2 = eta1 + rng.uniform(-0.4, 0.4, count)
    mass = 3.0969
    out = np.empty((count, 8), dtype=np.float32)
    for offset, (pt, phi, eta) in enumerate(
        ((pt1, phi1, eta1), (pt2, phi2, eta2))
    ):
        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)
        energy = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
        out[:, 4 * offset] = px
        out[:, 4 * offset + 1] = py
        out[:, 4 * offset + 2] = pz
        out[:, 4 * offset + 3] = energy
    return out


def build(cache_dir: Path | None, x: np.ndarray | None = None, z: np.ndarray | None = None):
    x = make_events(256, seed=1) if x is None else x
    z = make_events(256, seed=2) if z is None else z
    return CmsJpsiDoubleMuonLossFactory(
        x,
        z,
        dict(LOSS_CONFIG),
        daughter_masses=MUON_MASSES,
        stats_cache_dir=cache_dir,
    )


class LossStatsCacheTests(unittest.TestCase):
    def _assert_same_statistics(self, first, second) -> None:
        for key in (*_STATS_NUMPY_KEYS, *_STATS_TORCH_KEYS):
            a = getattr(first.x_space, key)
            b = getattr(second.x_space, key)
            if torch.is_tensor(a):
                self.assertTrue(torch.equal(a, b), f"x-space statistic {key} changed")
            else:
                np.testing.assert_array_equal(a, b, err_msg=key)

    def test_cache_hit_reproduces_the_computed_statistics_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            first = build(cache_dir)
            self.assertFalse(first.x_space.stats_cache_hit)
            self.assertFalse(first.z_space.stats_cache_hit)
            self.assertTrue(list(cache_dir.glob("*.npz")))
            second = build(cache_dir)
            self.assertTrue(second.x_space.stats_cache_hit)
            self.assertTrue(second.z_space.stats_cache_hit)
            self._assert_same_statistics(first, second)

    def test_corrupt_cache_degrades_to_fresh_computation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            reference = build(cache_dir)
            for path in cache_dir.glob("*.npz"):
                path.write_bytes(b"not an npz archive")
            rebuilt = build(cache_dir)
            self.assertFalse(rebuilt.x_space.stats_cache_hit)
            self._assert_same_statistics(reference, rebuilt)

    def test_different_data_gets_a_different_cache_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            build(cache_dir, x=make_events(256, seed=1))
            files_after_first = set(path.name for path in cache_dir.glob("*.npz"))
            build(cache_dir, x=make_events(256, seed=3))
            files_after_second = set(path.name for path in cache_dir.glob("*.npz"))
            new_files = files_after_second - files_after_first
            self.assertTrue(new_files, "different train arrays reused a cache entry")

    def test_no_cache_dir_performs_no_io(self) -> None:
        first = build(None)
        second = build(None)
        self.assertFalse(first.x_space.stats_cache_hit)
        self.assertFalse(second.x_space.stats_cache_hit)
        self._assert_same_statistics(first, second)


if __name__ == "__main__":
    unittest.main()
