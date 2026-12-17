"""Tests for the bench-analysis layer added after P1a.

* ``model_on_bench`` scores a candidate conditional response against the Delphes
  reference on the same truth events;
* ``a2_sensitivity`` injects tail / selection / strength errors and reports the
  detection significance of each audit statistic.

Both are pure-numpy layers, so they can be tested without a checkpoint or data.
"""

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

from a2_sensitivity import detected, inject, statistics  # noqa: E402
from model_on_bench import log_ratio, score  # noqa: E402
from paired_pilot_audit import card_r, kinematics  # noqa: E402


def make_truth(pairs: int = 2000, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mass = 9.46
    truth = np.zeros((pairs, 2, 4))
    for index in range(pairs):
        pt_pair = rng.exponential(5.0)
        phi = rng.uniform(0, 2 * math.pi)
        y = rng.normal(0, 0.8)
        p = math.sqrt(max(mass * mass / 4 - 0.105658 ** 2, 0))
        cos_theta = rng.uniform(-1, 1)
        sin_theta = math.sqrt(max(1 - cos_theta ** 2, 0))
        direction = np.array([sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta])
        for slot, sign in enumerate((1.0, -1.0)):
            spatial = sign * p * direction
            energy = math.sqrt(float(np.sum(spatial ** 2)) + 0.105658 ** 2)
            pb = spatial[2] * math.cosh(y) + energy * math.sinh(y)
            eb = energy * math.cosh(y) + spatial[2] * math.sinh(y)
            truth[index, slot] = [spatial[0] + 0.5 * pt_pair * math.cos(phi),
                                  spatial[1] + 0.5 * pt_pair * math.sin(phi), pb, eb]
    return truth


class ModelOnBenchTests(unittest.TestCase):
    def test_log_ratio_shape_and_value(self):
        truth = make_truth(50)
        ratio = log_ratio(truth, truth)
        self.assertEqual(ratio.shape, (50, 2))
        np.testing.assert_allclose(ratio, 0.0, atol=1e-12)

    def test_score_recovers_a_known_bias_and_width(self):
        truth = make_truth(1500)
        pt, eta = kinematics(truth)
        s = np.sqrt(np.log1p(card_r(pt, np.abs(eta)) ** 2))
        # reference = declared response; candidate = 1.5x wider, no bias
        rng = np.random.default_rng(0)
        reference_log = rng.normal(0.0, s)
        candidate_log = rng.normal(0.0, 1.5 * s)[None, ...]
        mask = np.ones_like(s, dtype=bool)
        block = score(candidate_log, reference_log, s, mask)
        self.assertAlmostEqual(block["width_ratio"], 1.5, delta=0.15)
        self.assertTrue(block["width_pass"] is False)
        self.assertLess(abs(block["bias_over_sigma_ref"]), 0.2)

    def test_score_flags_a_bias_of_one_sigma(self):
        truth = make_truth(1500)
        pt, eta = kinematics(truth)
        s = np.sqrt(np.log1p(card_r(pt, np.abs(eta)) ** 2))
        rng = np.random.default_rng(1)
        reference_log = rng.normal(0.0, s)
        candidate_log = rng.normal(1.0 * s, s)[None, ...]
        mask = np.ones_like(s, dtype=bool)
        block = score(candidate_log, reference_log, s, mask)
        self.assertGreater(abs(block["bias_over_sigma_ref"]), 0.5)
        self.assertFalse(block["bias_pass"])

    def test_identity_candidate_is_flagged(self):
        truth = make_truth(400)
        pt, eta = kinematics(truth)
        s = np.sqrt(np.log1p(card_r(pt, np.abs(eta)) ** 2))
        rng = np.random.default_rng(3)
        reference_log = rng.normal(0.0, s)          # a reference with real width
        block = score(np.zeros_like(s), reference_log, s, np.ones_like(s, dtype=bool))
        self.assertEqual(block["width_ratio"], 0.0)
        self.assertFalse(block["width_pass"])

    def test_forward_muons_outside_the_card_support_are_dropped(self):
        truth = make_truth(200)
        pt, eta = kinematics(truth)
        s = np.sqrt(np.log1p(card_r(pt, np.abs(eta)) ** 2))
        candidate_log = np.zeros_like(s)
        block = statistics(candidate_log, s)        # identity: z = s/2, finite only where s > 0
        self.assertEqual(block["n"] + block["n_dropped_outside_card_support"], s.size)


class A2SensitivityTests(unittest.TestCase):
    def test_reference_like_sample_is_not_flagged(self):
        truth = make_truth(3000)
        reference = inject(truth, kind="width", strength=1.0, seed=2)
        pt_truth, eta_truth = kinematics(truth)
        s = np.sqrt(np.log1p(card_r(pt_truth, np.abs(eta_truth)) ** 2))
        candidate_log = np.log(kinematics(reference)[0] / pt_truth)
        block = statistics(candidate_log.ravel(), s.ravel())
        self.assertFalse(detected(block)["any"])

    def test_width_error_is_detected(self):
        truth = make_truth(3000)
        pt_truth = kinematics(truth)[0]
        s = np.sqrt(np.log1p(card_r(pt_truth, np.abs(kinematics(truth)[1])) ** 2))
        candidate = inject(truth, kind="width", strength=1.5, seed=3)
        block = statistics(np.log(kinematics(candidate)[0] / pt_truth).ravel(), s.ravel())
        flags = detected(block)
        self.assertTrue(flags["by_width"])
        self.assertTrue(flags["any"])

    def test_heavy_tail_with_matched_width_is_caught_by_the_tail_statistic(self):
        truth = make_truth(6000)
        pt_truth = kinematics(truth)[0]
        s = np.sqrt(np.log1p(card_r(pt_truth, np.abs(kinematics(truth)[1])) ** 2))
        candidate = inject(truth, kind="tail", strength=4.0, seed=5)
        candidate_log = np.log(kinematics(candidate)[0] / pt_truth).ravel()
        block = statistics(candidate_log, s.ravel())
        reference_block = statistics(np.log(kinematics(
            inject(truth, kind="width", strength=1.0, seed=6))[0] / pt_truth).ravel(), s.ravel())
        self.assertGreater(block["tail_significance"], reference_block["tail_significance"] * 3)
        self.assertGreater(block["tail_rate"], reference_block["tail_rate"] * 3)

    def test_tail_injection_preserves_total_width(self):
        truth = make_truth(4000)
        pt_truth = kinematics(truth)[0]
        s = np.sqrt(np.log1p(card_r(pt_truth, np.abs(kinematics(truth)[1])) ** 2))
        gaussian = inject(truth, kind="width", strength=1.0, seed=7)
        heavy = inject(truth, kind="tail", strength=4.0, seed=7)
        width_gaussian = np.std(np.log(kinematics(gaussian)[0] / pt_truth))
        width_heavy = np.std(np.log(kinematics(heavy)[0] / pt_truth))
        self.assertAlmostEqual(width_heavy / width_gaussian, 1.0, delta=0.08)


if __name__ == "__main__":
    unittest.main()
