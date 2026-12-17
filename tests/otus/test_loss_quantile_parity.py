"""Numerical parity tests for the 2026-10-17 loss-path optimisations.

Three optimisations changed hot-path code that produces training numbers; each
gets a frozen-batch equivalence test against the pre-change algorithm:

1. ``_empirical_quantile_difference`` equal-count fast path (exact: uniform
   boundary grid) - compared against the original boundary-construction
   algorithm for zero and non-zero lower quantiles.
2. ``sliced_mass_w1`` moved from numpy/host to torch/device - compared against
   the original numpy-quantile implementation on a deterministic batch.
3. Zero-weight components are no longer computed for the loss (their keys and
   values are still available through ``distribution_components``); the loss
   value must equal the weighted sum of the full component dictionary.
"""

from __future__ import annotations

import sys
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
    CmsJpsiDoubleMuonLossFactory,
    _empirical_quantile_difference,
)

MUON_MASSES = (0.1056583755, 0.1056583755)


def reference_quantile_difference(first, second, *, lower_quantile=0.0):
    """Verbatim pre-2026-10-17 boundary construction (HEAD implementation)."""
    lower = float(lower_quantile)
    first_count, second_count = first.shape[0], second.shape[0]
    boundaries = torch.unique(
        torch.cat(
            [
                torch.arange(first_count + 1, dtype=first.dtype, device=first.device)
                / first_count,
                torch.arange(second_count + 1, dtype=first.dtype, device=first.device)
                / second_count,
                first.new_tensor([lower]),
            ]
        ),
        sorted=True,
    )
    boundaries = boundaries[boundaries >= lower]
    left, right = boundaries[:-1], boundaries[1:]
    positive = right > left
    left, right = left[positive], right[positive]
    midpoints = 0.5 * (left + right)
    first_index = torch.clamp(
        torch.floor(midpoints * first_count).to(torch.long), max=first_count - 1
    )
    second_index = torch.clamp(
        torch.floor(midpoints * second_count).to(torch.long), max=second_count - 1
    )
    weights = (right - left) / (1.0 - lower)
    return second[second_index] - first[first_index], weights


def wasserstein(diff, weights, p=2):
    if p == 1:
        return torch.sum(torch.abs(diff) * weights)
    return torch.sum(diff**2 * weights)


def make_events(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((count, 8), dtype=np.float32)
    mass = 3.0969
    for offset in (0, 4):
        pt = rng.uniform(3.0, 12.0, count)
        phi = rng.uniform(-np.pi, np.pi, count)
        eta = rng.uniform(-1.2, 1.2, count)
        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)
        energy = np.sqrt(px**2 + py**2 + pz**2 + mass**2)
        out[:, offset] = px
        out[:, offset + 1] = py
        out[:, offset + 2] = pz
        out[:, offset + 3] = energy
    return out


def build_factory(config: dict) -> CmsJpsiDoubleMuonLossFactory:
    x = make_events(512, seed=11)
    z = make_events(512, seed=12)
    return CmsJpsiDoubleMuonLossFactory(
        x, z, config, daughter_masses=MUON_MASSES
    )


class QuantileFastPathParityTests(unittest.TestCase):
    def _compare(self, first: torch.Tensor, second: torch.Tensor, lower: float, p: int):
        new_diff, new_weights = _empirical_quantile_difference(
            first, second, lower_quantile=lower
        )
        ref_diff, ref_weights = reference_quantile_difference(
            first, second, lower_quantile=lower
        )
        self.assertAlmostEqual(
            float(wasserstein(new_diff, new_weights, p)),
            float(wasserstein(ref_diff, ref_weights, p)),
            places=5,
        )

    def test_equal_counts_zero_lower_p2(self) -> None:
        a, _ = torch.sort(torch.randn(64, generator=torch.Generator().manual_seed(1)))
        b, _ = torch.sort(torch.randn(64, generator=torch.Generator().manual_seed(2)))
        self._compare(a, b, 0.0, 2)

    def test_equal_counts_zero_lower_p1(self) -> None:
        a, _ = torch.sort(torch.randn(97, generator=torch.Generator().manual_seed(3)))
        b, _ = torch.sort(torch.randn(97, generator=torch.Generator().manual_seed(4)))
        self._compare(a, b, 0.0, 1)

    def test_unequal_counts_zero_lower(self) -> None:
        a, _ = torch.sort(torch.randn(64, generator=torch.Generator().manual_seed(5)))
        b, _ = torch.sort(torch.randn(41, generator=torch.Generator().manual_seed(6)))
        self._compare(a, b, 0.0, 2)

    def test_unequal_counts_tail_lower(self) -> None:
        a, _ = torch.sort(torch.randn(64, generator=torch.Generator().manual_seed(7)))
        b, _ = torch.sort(torch.randn(41, generator=torch.Generator().manual_seed(8)))
        self._compare(a, b, 0.8, 1)

    def test_equal_counts_are_the_plain_sorted_pair_mean(self) -> None:
        a, _ = torch.sort(torch.randn(128, generator=torch.Generator().manual_seed(9)))
        b, _ = torch.sort(torch.randn(128, generator=torch.Generator().manual_seed(10)))
        diff, weights = _empirical_quantile_difference(a, b)
        expected = torch.mean((a - b) ** 2)
        self.assertAlmostEqual(float(torch.sum(diff**2 * weights)), float(expected), places=6)

    def test_gradients_flow_through_the_fast_path(self) -> None:
        a, _ = torch.sort(torch.randn(32, generator=torch.Generator().manual_seed(11)))
        b = torch.sort(torch.randn(32, generator=torch.Generator().manual_seed(12)))[0]
        b.requires_grad_(True)
        diff, weights = _empirical_quantile_difference(a, b)
        torch.sum(diff**2 * weights).backward()
        self.assertIsNotNone(b.grad)
        self.assertTrue(torch.isfinite(b.grad).all())


class SlicedMassW1ParityTests(unittest.TestCase):
    """Old numpy-quantile implementation vs the device-side rewrite."""

    def _reference(self, space, truth: torch.Tensor, pred: torch.Tensor) -> float:
        min_events = max(2, int(space.sliced_mass_min_events))
        if truth.shape[0] < min_events or pred.shape[0] < min_events:
            return 0.0
        truth_pt = torch.hypot(truth[:, 0] + truth[:, 4], truth[:, 1] + truth[:, 5])
        pred_pt = torch.hypot(pred[:, 0] + pred[:, 4], pred[:, 1] + pred[:, 5])
        quantiles = np.linspace(0.0, 1.0, int(space.sliced_mass_slices) + 1)
        edges = np.quantile(truth_pt.detach().cpu().numpy(), quantiles)
        edges[0] -= 1e-6
        edges[-1] += 1e-6
        truth_mass = space.standardize_mass(space.invariant_mass(truth))
        pred_mass = space.standardize_mass(space.invariant_mass(pred))
        total = truth.new_tensor(0.0)
        used = 0
        for lo, hi in zip(edges[:-1], edges[1:]):
            if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                continue
            slice_truth = (truth_pt >= lo) & (truth_pt < hi)
            slice_pred = (pred_pt >= lo) & (pred_pt < hi)
            if int(slice_truth.sum()) < min_events or int(slice_pred.sum()) < min_events:
                continue
            total = total + space.wasserstein_1d_sorted(
                truth_mass[slice_truth], pred_mass[slice_pred]
            )
            used += 1
        if used == 0:
            return 0.0
        return float(total / used)

    def test_matches_pre_rewrite_value(self) -> None:
        config = {
            "kind": "cms_jpsi_doublemuon_loss",
            "num_slices": 8,
            "sliced_mass_w1": 0.5,
            "sliced_mass_w1_slices": 4,
            "sliced_mass_w1_min_events": 32,
        }
        factory = build_factory(config)
        truth = torch.as_tensor(make_events(512, seed=21))
        pred = torch.as_tensor(make_events(512, seed=22))
        new = float(factory.x_space.sliced_mass_w1(truth, pred))
        old = self._reference(factory.x_space, truth, pred)
        self.assertGreater(old, 0.0)
        self.assertLess(abs(new - old) / old, 1e-3)

    def test_thin_slices_and_small_batches_return_zero(self) -> None:
        config = {
            "kind": "cms_jpsi_doublemuon_loss",
            "num_slices": 8,
            "sliced_mass_w1": 0.5,
            "sliced_mass_w1_slices": 4,
            "sliced_mass_w1_min_events": 512,
        }
        factory = build_factory(config)
        truth = torch.as_tensor(make_events(64, seed=23))
        pred = torch.as_tensor(make_events(64, seed=24))
        self.assertEqual(float(factory.x_space.sliced_mass_w1(truth, pred)), 0.0)

    def test_identical_distributions_return_zero(self) -> None:
        config = {
            "kind": "cms_jpsi_doublemuon_loss",
            "num_slices": 8,
            "sliced_mass_w1": 0.5,
            "sliced_mass_w1_slices": 4,
            "sliced_mass_w1_min_events": 32,
        }
        factory = build_factory(config)
        truth = torch.as_tensor(make_events(512, seed=25))
        self.assertAlmostEqual(
            float(factory.x_space.sliced_mass_w1(truth, truth)), 0.0, places=6
        )


class ZeroWeightComponentTests(unittest.TestCase):
    def test_loss_path_equals_full_weighted_sum(self) -> None:
        # Zero-weight knobs that do NOT consume the RNG: the sliced-Wasserstein
        # components draw random projections, so the config keeps every
        # stochastic term non-zero (mass_kin_swd in particular, which is
        # computed on the diagnostic path and skipped on the loss path) and
        # only switches off deterministic components. Seeding before each call
        # then makes the remaining stochastic terms identical.
        config = {
            "kind": "cms_jpsi_doublemuon_loss",
            "num_slices": 8,
            "mass_w1": 0.0,
            "resonance_mass_w1": 0.0,
            "sliced_mass_w1": 0.0,
            "mmd": 0.0,
            "mass_kin_swd": 0.5,
            "raw_swd": 0.5,
            "physics_swd": 0.5,
        }
        factory = build_factory(config)
        truth = torch.as_tensor(make_events(256, seed=31))
        pred = torch.as_tensor(make_events(256, seed=32))
        torch.manual_seed(7)
        fast = factory._weighted_distribution_loss(
            factory.x_space, truth, pred, "x"
        )
        torch.manual_seed(7)
        full = factory.x_space.distribution_components(truth, pred)
        expected = truth.new_tensor(0.0)
        for key, value in full.items():
            expected = expected + float(factory.x_space.weights.get(key, 0.0)) * value
        self.assertAlmostEqual(float(fast), float(expected), places=6)

    def test_full_component_dictionary_is_unchanged(self) -> None:
        config = {
            "kind": "cms_jpsi_doublemuon_loss",
            "num_slices": 8,
            "mass_w1": 0.0,
            "resonance_mass_w1": 0.0,
            "mass_kin_swd": 0.0,
            "sliced_mass_w1": 0.0,
            "mmd": 0.0,
        }
        factory = build_factory(config)
        truth = torch.as_tensor(make_events(128, seed=33))
        pred = torch.as_tensor(make_events(128, seed=34))
        components = factory.x_space.distribution_components(truth, pred)
        self.assertIn("mass_w1", components)
        self.assertIn("resonance_mass_w1", components)
        self.assertIn("mass_kin_swd", components)
        self.assertIn("sliced_mass_w1", components)
        self.assertIn("mmd", components)


if __name__ == "__main__":
    unittest.main()
