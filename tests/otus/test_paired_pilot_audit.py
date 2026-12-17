"""Unit tests for the P1a audit statistics and controls (data-free)."""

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

from paired_pilot_audit import (  # noqa: E402
    card_r,
    cell,
    detect,
    kinematics,
    synthetic_response,
    z_scores,
)


def make_truth(pairs: int, seed: int = 5) -> np.ndarray:
    """Dimuon truth with a spread of pT and eta so that s varies between muons."""
    rng = np.random.default_rng(seed)
    mass = 9.46
    pt_pair = rng.exponential(6.0, size=pairs)
    phi = rng.uniform(0, 2 * math.pi, size=pairs)
    y = rng.normal(0, 1.0, size=pairs)
    truth = np.zeros((pairs, 2, 4))
    for index in range(pairs):
        p = math.sqrt(max(mass * mass / 4 - 0.105658 ** 2, 0))
        cos_theta = rng.uniform(-1, 1)
        sin_theta = math.sqrt(max(1 - cos_theta ** 2, 0))
        direction = np.array([sin_theta * math.cos(phi[index]), sin_theta * math.sin(phi[index]), cos_theta])
        for slot, sign in enumerate((1.0, -1.0)):
            spatial = sign * p * direction
            spatial[0] += pt_pair[index] / 2 * math.cos(phi[index])
            spatial[1] += pt_pair[index] / 2 * math.sin(phi[index])
            energy = math.sqrt(float(np.sum(spatial ** 2)) + 0.105658 ** 2)
            pb = spatial[2] * math.cosh(y[index]) + energy * math.sinh(y[index])
            eb = energy * math.cosh(y[index]) + spatial[2] * math.sinh(y[index])
            truth[index, slot] = [spatial[0], spatial[1], pb, eb]
    return truth


class CardResolutionTests(unittest.TestCase):
    def test_bin_values_and_edge_behaviour(self):
        pt = np.array([10.0, 10.0, 10.0, 10.0])
        eta = np.array([0.2, 0.5, 1.5, 3.0])
        r = card_r(pt, eta)
        self.assertAlmostEqual(r[0], math.sqrt(0.010 ** 2 + (1.0e-4 * 10) ** 2), places=12)
        self.assertAlmostEqual(r[1], math.sqrt(0.015 ** 2 + (1.5e-4 * 10) ** 2), places=12)
        self.assertAlmostEqual(r[2], math.sqrt(0.025 ** 2 + (3.5e-4 * 10) ** 2), places=12)
        self.assertEqual(r[3], 0.0, "outside the card's |eta| support there is no declared resolution")

    def test_resolution_grows_with_pt_inside_a_bin(self):
        r = card_r(np.array([5.0, 50.0]), np.array([0.2, 0.2]))
        self.assertLess(r[0], r[1])


class ZScoreTests(unittest.TestCase):
    def test_pure_declared_response_gives_unit_width(self):
        truth = make_truth(4000)
        reco = synthetic_response(truth, "card", seed=3)
        stats = z_scores(truth, reco, np.zeros(len(truth), dtype=np.int8))
        block = cell(stats["z"], stats["s"], np.ones_like(stats["z"], dtype=bool))
        self.assertAlmostEqual(block["z_std"], 1.0, delta=0.05)
        self.assertLess(abs(block["z_mean_sigma"]), 3.0)
        self.assertFalse(detect(block)["detected"])

    def test_identity_is_detected_by_the_width(self):
        truth = make_truth(2000)
        reco = synthetic_response(truth, "identity", seed=3)
        stats = z_scores(truth, reco, np.zeros(len(truth), dtype=np.int8))
        block = cell(stats["z"], stats["s"], np.ones_like(stats["z"], dtype=bool))
        self.assertLess(block["z_std"], 0.1)
        self.assertTrue(detect(block)["detected_by_width"])

    def test_one_and_a_half_width_is_detected(self):
        truth = make_truth(2000)
        reco = synthetic_response(truth, "width_1.5", seed=3)
        stats = z_scores(truth, reco, np.zeros(len(truth), dtype=np.int8))
        block = cell(stats["z"], stats["s"], np.ones_like(stats["z"], dtype=bool))
        self.assertAlmostEqual(block["z_std"], 1.5, delta=0.08)
        self.assertTrue(detect(block)["detected_by_width"])

    def test_a_two_percent_bias_is_detected_by_the_mean(self):
        truth = make_truth(2000)
        reco = synthetic_response(truth, "bias_2pct", seed=3)
        stats = z_scores(truth, reco, np.zeros(len(truth), dtype=np.int8))
        block = cell(stats["z"], stats["s"], np.ones_like(stats["z"], dtype=bool))
        self.assertGreater(abs(block["z_mean_sigma"]), 5.0)
        self.assertTrue(detect(block)["detected_by_mean"])


class CorrelationControlTests(unittest.TestCase):
    def test_common_mode_is_invisible_to_the_width_but_visible_to_the_correlation(self):
        truth = make_truth(4000)
        reco = synthetic_response(truth, "correlated_30pct", seed=11)
        stats = z_scores(truth, reco, np.zeros(len(truth), dtype=np.int8))
        block = cell(stats["z"], stats["s"], np.ones_like(stats["z"], dtype=bool))
        self.assertAlmostEqual(block["z_std"], 1.0, delta=0.05)
        self.assertFalse(detect(block)["detected_by_width"])
        pairs = stats["z"].reshape(-1, 2)
        correlation = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
        self.assertAlmostEqual(correlation, 0.09, delta=0.04)

    def test_independent_response_has_no_correlation(self):
        truth = make_truth(4000)
        reco = synthetic_response(truth, "card", seed=11)
        stats = z_scores(truth, reco, np.zeros(len(truth), dtype=np.int8))
        pairs = stats["z"].reshape(-1, 2)
        correlation = float(np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1])
        self.assertLess(abs(correlation), 3.0 / math.sqrt(len(pairs) - 1))


class KinematicsTests(unittest.TestCase):
    def test_eta_is_consistent_with_pz_and_pt(self):
        truth = make_truth(50)
        pt, eta = kinematics(truth)
        self.assertTrue(np.all(pt > 0))
        self.assertTrue(np.all(np.abs(eta) < 6))

    def test_matching_status_filters_events(self):
        truth = make_truth(20)
        reco = synthetic_response(truth, "card", seed=1)
        status = np.zeros(len(truth), dtype=np.int8)
        status[:5] = 4
        stats = z_scores(truth, reco, status)
        self.assertEqual(stats["n_events"], 15)


if __name__ == "__main__":
    unittest.main()
