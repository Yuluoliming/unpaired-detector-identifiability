"""Unit tests for the A2.3 decode-only kernel calibration probe."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from kernel_decode_probe import (  # noqa: E402
    WIDTH_METRIC_NAMES,
    apply_scale,
    recommend_scale,
    width_estimators,
    within_metrics,
)


class ApplyScaleTests(unittest.TestCase):
    def test_sets_scale_without_mutating_input(self):
        spec = {"eta_bins": [0.0, 1.0], "logpt_a": [0.01], "logpt_b": [0.5], "scale": 1.0}
        scaled = apply_scale(spec, 2.5)
        self.assertEqual(scaled["scale"], 2.5)
        self.assertEqual(spec["scale"], 1.0)
        self.assertIsNot(scaled, spec)


class WithinMetricsTests(unittest.TestCase):
    def test_decomposition_and_fraction(self):
        rng = np.random.default_rng(5)
        events, draws = 2000, 200
        across = rng.normal(scale=1.5, size=events)
        sigma = 0.4
        matrix = across[:, None] + sigma * rng.normal(size=(events, draws))
        metrics = within_metrics(matrix)
        expected_fraction = sigma**2 / (sigma**2 + across.var(ddof=0))
        self.assertAlmostEqual(metrics["noise_variance_fraction"], expected_fraction, places=2)
        self.assertAlmostEqual(metrics["within_std_median_gev"], sigma, places=2)
        self.assertAlmostEqual(metrics["sigma_only_within_gev"], sigma, places=2)

    def test_zero_variance_matrix(self):
        matrix = np.zeros((10, 4))
        metrics = within_metrics(matrix)
        self.assertEqual(metrics["within_std_median_gev"], 0.0)
        self.assertEqual(metrics["noise_variance_fraction"], 0.0)


class WidthEstimatorTests(unittest.TestCase):
    """The three within-z estimators are named and kept distinct (2026-10-06).

    The grid's central estimator bug was solving a constraint on the MEDIAN of
    per-event stds while the decoded spectrum follows the RMS channel; the two
    differ by 1.23-1.25x once the per-event widths are heavy-tailed.
    """

    def _heavy_tailed_matrix(self):
        rng = np.random.default_rng(11)
        events, draws = 4000, 64
        across = rng.normal(scale=0.0148, size=events)
        # lognormal per-event widths: heavy right tail, as measured on the
        # J/psi fixed-z decode (std mean 25.7 MeV, per-event spread ~16 MeV).
        per_event = rng.lognormal(mean=np.log(0.0244), sigma=0.55, size=events)
        return across[:, None] + per_event[:, None] * rng.normal(size=(events, draws))

    def test_names_cover_every_metric_choice(self):
        metrics = within_metrics(self._heavy_tailed_matrix())
        self.assertEqual(tuple(width_estimators(metrics)), WIDTH_METRIC_NAMES)

    def test_rms_sits_above_the_median_on_heavy_tails(self):
        metrics = within_metrics(self._heavy_tailed_matrix())
        out = width_estimators(metrics)
        self.assertGreater(out["std_rms"], out["std_median"])
        self.assertGreater(out["std_rms"] / out["std_median"], 1.05)
        self.assertAlmostEqual(
            out["std_rms"] / out["std_median"], 1.23, delta=0.15
        )

    def test_std_is_the_legacy_alias_of_std_median(self):
        out = width_estimators(within_metrics(self._heavy_tailed_matrix()))
        self.assertEqual(out["std"], out["std_median"])

    def test_rms_equals_the_sqrt_of_the_mean_within_variance(self):
        metrics = within_metrics(self._heavy_tailed_matrix())
        self.assertAlmostEqual(
            width_estimators(metrics)["std_rms"],
            math.sqrt(max(metrics["within_variance_mean_gev2"], 0.0))
            if "within_variance_mean_gev2" in metrics
            else metrics["sigma_only_within_gev"],
            places=12,
        )


class RecommendScaleTests(unittest.TestCase):
    def test_interpolates_the_crossing(self):
        points = [(0.5, 0.05), (1.0, 0.10), (2.0, 0.20)]
        self.assertAlmostEqual(recommend_scale(points, 0.125), 1.25, places=6)

    def test_target_below_all_returns_smallest_scale(self):
        points = [(0.5, 0.05), (1.0, 0.10)]
        self.assertAlmostEqual(recommend_scale(points, 0.01), 0.5)

    def test_target_above_all_returns_closest(self):
        points = [(0.5, 0.05), (2.0, 0.11)]
        self.assertAlmostEqual(recommend_scale(points, 1.0), 2.0)

    def test_unsorted_input_is_sorted(self):
        points = [(2.0, 0.20), (0.5, 0.05), (1.0, 0.10)]
        self.assertAlmostEqual(recommend_scale(points, 0.15), 1.5, places=6)

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            recommend_scale([], 1.0)


if __name__ == "__main__":
    unittest.main()
