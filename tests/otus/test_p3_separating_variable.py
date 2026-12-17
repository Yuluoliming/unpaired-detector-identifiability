"""Tests for the P3 separating-variable analysis."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from p3_separating_variable import (  # noqa: E402
    binned_residual,
    collapse_metric,
    dynamic_range,
    matched_weights,
    variables_of,
    weighted_stats,
)

MU = 0.105658


def four_vector(pt, eta, phi):
    px, py, pz = pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)
    energy = math.sqrt(px * px + py * py + pz * pz + MU * MU)
    return [px, py, pz, energy]


class VariableTests(unittest.TestCase):
    def test_collinear_pair(self):
        # two muons with the same pT and phi sum to a massless-like pair: m = 2*mu
        z = np.array([four_vector(5.0, 0.0, 0.0) + four_vector(5.0, 0.0, 0.0)], dtype=np.float64)
        info = variables_of(z)
        self.assertAlmostEqual(float(info["pair_pt"][0]), 10.0, places=6)
        self.assertAlmostEqual(float(info["delta_r"][0]), 0.0, places=9)
        self.assertAlmostEqual(float(info["mass"][0]), 2 * MU, places=6)
        self.assertAlmostEqual(float(info["mass_over_pt"][0]), 2 * MU / 10.0, places=6)

    def test_back_to_back_pair_has_large_delta_r(self):
        z = np.array([four_vector(6.0, 0.3, 0.0) + four_vector(6.0, -0.3, math.pi)], dtype=np.float64)
        info = variables_of(z)
        self.assertAlmostEqual(float(info["delta_r"][0]), math.hypot(0.6, math.pi), places=6)
        self.assertLess(float(info["pair_pt"][0]), 1e-9)

    def test_binned_residual_recovers_the_standard_deviation(self):
        rng = np.random.default_rng(3)
        variable = rng.uniform(0, 10, size=20000)
        residual = rng.normal(0.0, 0.02, size=20000)
        rows = binned_residual(variable, residual, np.linspace(0, 10, 11), sigma_ref_mev=20.0)
        self.assertEqual(len(rows), 10)
        for row in rows:
            self.assertAlmostEqual(row["residual_std_mev"], 20.0, delta=1.5)
            self.assertAlmostEqual(row["residual_std_over_sigma_ref"], 1.0, delta=0.08)

    def test_sparse_bins_are_dropped(self):
        variable = np.concatenate([np.full(500, 5.0), np.full(5, 7.0)])
        residual = np.zeros_like(variable)
        rows = binned_residual(variable, residual, np.linspace(0, 10, 11), 1.0)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n"], 500)


class MatchedWeightTests(unittest.TestCase):
    def test_weights_make_the_target_match_the_reference_where_support_allows(self):
        rng = np.random.default_rng(5)
        reference = rng.normal(0.0, 1.0, size=50000)
        target = rng.normal(2.0, 1.0, size=50000)
        edges = np.linspace(-4, 6, 21)
        weights = matched_weights(reference, target, edges)
        ref_counts, _ = np.histogram(reference, bins=edges)
        tgt_counts, _ = np.histogram(target, bins=edges)
        weighted_counts, _ = np.histogram(target, bins=edges, weights=weights)
        ref_density = ref_counts / ref_counts.sum()
        weighted_density = weighted_counts / weighted_counts.sum()
        for index, (a, b) in enumerate(zip(ref_density, weighted_density)):
            # only where the target has enough events can the shape be matched:
            # an empty target bin cannot be filled by reweighting
            if a > 1e-4 and tgt_counts[index] >= 200:
                self.assertAlmostEqual(b / a, 1.0, delta=0.08)

    def test_weights_are_constant_inside_each_bin(self):
        rng = np.random.default_rng(11)
        reference = rng.normal(0.0, 1.0, size=20000)
        target = rng.normal(3.0, 1.0, size=20000)
        edges = np.linspace(-4, 6, 21)
        weights = matched_weights(reference, target, edges)
        index = np.clip(np.digitize(target, edges) - 1, 0, len(edges) - 2)
        inside = (target >= edges[0]) & (target < edges[-1])
        for bin_index in np.unique(index[inside]):
            local = weights[inside & (index == bin_index)]
            if local.size:
                self.assertLess(float(local.max() - local.min()), 1e-12)

    def test_matched_shape_is_proportional_to_the_reference_over_the_overlap(self):
        """The property the reweighting exists for: shape, not absolute scale."""
        rng = np.random.default_rng(13)
        reference = rng.normal(0.0, 1.0, size=40000)
        target = rng.normal(0.5, 1.2, size=40000)
        edges = np.linspace(-4, 6, 21)
        weights = matched_weights(reference, target, edges)
        ref_counts, _ = np.histogram(reference, bins=edges)
        tgt_counts, _ = np.histogram(target, bins=edges)
        weighted, _ = np.histogram(target, bins=edges, weights=weights)
        ratios = []
        for index in range(len(ref_counts)):
            if ref_counts[index] >= 200 and tgt_counts[index] >= 200:
                ratios.append(weighted[index] / weighted.sum() * ref_counts.sum() / ref_counts[index])
        self.assertGreater(len(ratios), 8)
        self.assertLess(float(np.std(ratios) / np.mean(ratios)), 0.03)

    def test_weights_are_zero_outside_the_support(self):
        reference = np.linspace(0, 1, 1000)
        target = np.linspace(0, 3, 1000)
        weights = matched_weights(reference, target, np.linspace(0, 1, 11))
        self.assertEqual(float(weights[target > 1.0].sum()), 0.0)

    def test_weighted_stats_recovers_the_input(self):
        rng = np.random.default_rng(7)
        residual = rng.normal(0.01, 0.05, size=8000)
        weights = np.ones_like(residual)
        block = weighted_stats(residual, weights, sigma_ref_mev=50.0)
        self.assertAlmostEqual(block["residual_mean_mev"], 10.0, delta=2.0)
        self.assertAlmostEqual(block["residual_std_mev"], 50.0, delta=2.0)
        self.assertAlmostEqual(block["residual_std_over_sigma_ref"], 1.0, delta=0.05)


class CollapseMetricTests(unittest.TestCase):
    @staticmethod
    def curves_from(scale_by_region, variable="v", slope=0.0):
        centers = [1.0, 2.0, 3.0, 4.0]
        curves = {}
        for region, scale in scale_by_region.items():
            curves[region] = [{"center": c, "residual_std_mev": scale * (c ** slope),
                               "residual_std_over_sigma_ref": scale * (c ** slope)} for c in centers]
        return curves

    def test_a_variable_that_collapses_scores_lower_than_one_that_does_not(self):
        collapsing = self.curves_from({"a": 5.0, "b": 5.1, "c": 4.9})
        not_collapsing = self.curves_from({"a": 1.0, "b": 10.0, "c": 100.0})
        good = collapse_metric(collapsing, "residual_std_over_sigma_ref")
        bad = collapse_metric(not_collapsing, "residual_std_over_sigma_ref")
        self.assertLess(good["mean_dex_spread"], bad["mean_dex_spread"])
        self.assertEqual(good["bins_with_all_regions"], 4)

    def test_bins_need_two_regions_to_count(self):
        single = {"a": [{"center": 1.0, "residual_std_mev": 1.0,
                         "residual_std_over_sigma_ref": 1.0}]}
        stats = collapse_metric(single, "residual_std_over_sigma_ref")
        self.assertEqual(stats["shared_bins"], 0)

    def test_dynamic_range_sees_a_rising_curve(self):
        flat = dynamic_range(self.curves_from({"a": 1.0}), "residual_std_over_sigma_ref")
        rising = dynamic_range(self.curves_from({"a": 1.0}, slope=2.0), "residual_std_over_sigma_ref")
        self.assertLess(flat, 1e-9)
        self.assertGreater(rising, 1.0)   # centres 1..4 with slope 2 span a factor 16


if __name__ == "__main__":
    unittest.main()
