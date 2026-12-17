"""Unit tests for the P1a paired adapter (matching, envelope, group split)."""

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

from paired_delphes import (  # noqa: E402
    ENVELOPE,
    delta_r,
    four_vector,
    group_split,
    match_sample,
    truth_envelope_mask,
)

MU = 0.105658


def pair_from_pt_eta_phi(pt_minus, eta_minus, phi_minus, pt_plus, eta_plus, phi_plus):
    return np.stack(
        [
            four_vector(np.array([pt_minus]), np.array([eta_minus]), np.array([phi_minus]), MU)[0],
            four_vector(np.array([pt_plus]), np.array([eta_plus]), np.array([phi_plus]), MU)[0],
        ]
    )


def muon_collection(entries):
    """entries: list per event of (pt, eta, phi, charge)."""
    return {
        "PT": np.array([[e[0] for e in event] for event in entries], dtype=object),
        "Eta": np.array([[e[1] for e in event] for event in entries], dtype=object),
        "Phi": np.array([[e[2] for e in event] for event in entries], dtype=object),
        "Charge": np.array([[e[3] for e in event] for event in entries], dtype=object),
    }


class EnvelopeTests(unittest.TestCase):
    def test_inside_and_outside(self):
        truth = np.zeros((4, 2, 4))
        # inside: pT 5 GeV, eta 0.5 both muons
        for index in (0, 1):
            truth[0, index] = pair_from_pt_eta_phi(5.0, 0.5, 0.0, 5.0, 0.5, 0.0)[index]
        # soft: pT 1.5 GeV
        for index in (0, 1):
            truth[1, index] = pair_from_pt_eta_phi(1.5, 0.3, 0.0, 1.5, 0.3, 0.0)[index]
        # forward: eta 2.6
        for index in (0, 1):
            truth[2, index] = pair_from_pt_eta_phi(6.0, 2.6, 0.0, 6.0, 2.6, 0.0)[index]
        # asymmetric: one muon soft
        truth[3] = pair_from_pt_eta_phi(6.0, 0.2, 0.0, 1.0, 0.2, 0.0)
        mask = truth_envelope_mask(truth)
        np.testing.assert_array_equal(mask[0], [True, True])
        np.testing.assert_array_equal(mask[1], [False, False])
        np.testing.assert_array_equal(mask[2], [False, False])
        np.testing.assert_array_equal(mask[3], [True, False])
        self.assertEqual(ENVELOPE["abs_eta_max"], 2.4)
        self.assertEqual(ENVELOPE["pt_min_gev"], 2.0)


class MatchingTests(unittest.TestCase):
    def test_unambiguous_match_with_reversed_collection_order(self):
        truth = pair_from_pt_eta_phi(40.0, 0.4, 0.1, 30.0, -0.9, 2.0)[None, ...]
        # Delphes does not preserve order: put mu+ first
        muons = muon_collection([[(30.0, -0.9, 2.0, 1), (40.0, 0.4, 0.1, -1)]])
        reco, status, dr, max_dr, envelope = match_sample(truth, muons)
        self.assertEqual(status[0], 0)
        self.assertLess(max_dr, 1e-6)
        np.testing.assert_allclose(reco[0, 0][:2], truth[0, 0][:2], rtol=1e-9)
        np.testing.assert_allclose(reco[0, 1][:2], truth[0, 1][:2], rtol=1e-9)
        self.assertAlmostEqual(envelope, 1.0)

    def test_missing_muon_is_status_one(self):
        truth = pair_from_pt_eta_phi(40.0, 0.4, 0.1, 30.0, -0.9, 2.0)[None, ...]
        muons = muon_collection([[(40.0, 0.4, 0.1, -1)]])
        _, status, _, _, _ = match_sample(truth, muons)
        self.assertEqual(status[0], 1)

    def test_empty_collection_is_status_two(self):
        truth = pair_from_pt_eta_phi(40.0, 0.4, 0.1, 30.0, -0.9, 2.0)[None, ...]
        _, status, _, _, _ = match_sample(truth, muon_collection([[]]))
        self.assertEqual(status[0], 2)

    def test_ambiguous_candidate_is_flagged(self):
        truth = pair_from_pt_eta_phi(40.0, 0.4, 0.1, 30.0, -0.9, 2.0)[None, ...]
        # two mu- candidates at the same direction
        muons = muon_collection([[(40.0, 0.4, 0.1, -1), (41.0, 0.4, 0.1, -1), (30.0, -0.9, 2.0, 1)]])
        _, status, _, _, _ = match_sample(truth, muons)
        self.assertEqual(status[0], 3)

    def test_truth_outside_envelope_is_status_four(self):
        truth = pair_from_pt_eta_phi(40.0, 0.4, 0.1, 1.2, -0.9, 2.0)[None, ...]
        _, status, _, _, envelope = match_sample(truth, muon_collection([[(40.0, 0.4, 0.1, -1)]]))
        self.assertEqual(status[0], 4)
        self.assertEqual(envelope, 0.0)

    def test_delta_r_threshold_rejects_a_far_candidate(self):
        truth = pair_from_pt_eta_phi(40.0, 0.4, 0.1, 30.0, -0.9, 2.0)[None, ...]
        muons = muon_collection([[(40.0, 1.6, 0.1, -1), (30.0, -0.9, 2.0, 1)]])
        _, status, _, _, _ = match_sample(truth, muons)
        self.assertEqual(status[0], 1)

    def test_delta_r_is_zero_for_identical_directions_and_large_opposite(self):
        a = pair_from_pt_eta_phi(10.0, 0.7, 1.0, 10.0, 0.7, 1.0)
        self.assertLess(delta_r(a[0], a[0]), 1e-12)
        b = pair_from_pt_eta_phi(10.0, 0.7, 1.0 + math.pi, 10.0, 0.7, 1.0)
        self.assertAlmostEqual(delta_r(b[0], b[0]), 0.0, places=12)


class SplitTests(unittest.TestCase):
    def test_groups_never_cross_splits_and_fractions_are_seventy_ten_twenty(self):
        rows = np.repeat(np.arange(1000), 2)          # two replicas per group
        split = group_split(rows, seed=5)
        mapping = {}
        for row, value in zip(rows.tolist(), split.tolist()):
            mapping.setdefault(row, value)
            self.assertEqual(mapping[row], value, "a group landed in two splits")
        fractions = np.array([(split == code).mean() for code in (0, 1, 2)])
        np.testing.assert_allclose(fractions, [0.7, 0.1, 0.2], atol=0.02)

    def test_split_is_deterministic_in_the_seed(self):
        rows = np.arange(500)
        np.testing.assert_array_equal(group_split(rows, seed=1), group_split(rows, seed=1))
        self.assertFalse(np.array_equal(group_split(rows, seed=1), group_split(rows, seed=2)))


if __name__ == "__main__":
    unittest.main()
