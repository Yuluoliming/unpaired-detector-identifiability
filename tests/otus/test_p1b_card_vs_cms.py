"""Tests for the P1b card-vs-CMS comparison statistics."""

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

from p1b_card_vs_cms import (  # noqa: E402
    bootstrap_sigma,
    estimators,
    load_block,
    mass_of,
    per_muon,
)

MU = 0.105658


def four_vector(pt, eta, phi):
    px, py, pz = pt * math.cos(phi), pt * math.sin(phi), pt * math.sinh(eta)
    return [px, py, pz, math.sqrt(px * px + py * py + pz * pz + MU * MU)]


class KinematicsTests(unittest.TestCase):
    def test_per_muon_pt_and_eta(self):
        pair = np.array([[four_vector(10.0, 0.5, 0.0), four_vector(4.0, -1.5, 1.0)]])
        pt, eta = per_muon(pair)
        np.testing.assert_allclose(pt[0], [10.0, 4.0], rtol=1e-9)
        np.testing.assert_allclose(eta[0], [0.5, 1.5], rtol=1e-9)

    def test_pair_mass_is_invariant_under_a_boost_along_z(self):
        pair = np.array([[four_vector(20.0, 0.9, 0.3), four_vector(15.0, -0.4, 2.1)]])
        reference = mass_of(pair)[0]
        boosted = pair.copy()
        rapidity = 1.2
        for index in (0, 1):
            px, py, pz, energy = (float(value) for value in boosted[0, index])
            mass = math.sqrt(max(energy ** 2 - px ** 2 - py ** 2 - pz ** 2, 0.0))
            mt = math.sqrt(mass * mass + px * px + py * py)
            # a z-boost adds to the particle's own rapidity, so use y_particle + y
            y_particle = math.asinh(pz / mt)
            y_new = y_particle + rapidity
            boosted[0, index] = [px, py, mt * math.sinh(y_new), mt * math.cosh(y_new)]
        self.assertAlmostEqual(float(mass_of(boosted)[0]), float(reference), places=6)


class EstimatorTests(unittest.TestCase):
    def test_estimators_agree_on_a_gaussian(self):
        rng = np.random.default_rng(2)
        values = rng.normal(0.0, 0.05, size=200000)
        block = estimators(values)
        for key in ("std", "sigma_from_median", "rms_about_zero"):
            self.assertAlmostEqual(block[key], 0.05, delta=0.001)
        self.assertAlmostEqual(block["half_68"], 0.05, delta=0.002)
        self.assertAlmostEqual(block["mean"], 0.0, delta=0.001)

    def test_estimators_are_robust_to_a_shift(self):
        rng = np.random.default_rng(4)
        values = rng.normal(0.2, 0.05, size=100000)   # a pure mean shift
        block = estimators(values)
        self.assertAlmostEqual(block["median"], 0.2, delta=0.001)
        self.assertAlmostEqual(block["sigma_from_median"], 0.05, delta=0.002)

    def test_too_few_values_gives_an_empty_block(self):
        self.assertEqual(estimators(np.zeros(4)), {})


class BootstrapTests(unittest.TestCase):
    def test_bootstrap_recovers_the_standard_deviation_and_its_error(self):
        rng = np.random.default_rng(6)
        events = 4000
        values = rng.normal(0.0, 0.03, size=(events, 2))
        groups = np.repeat(np.arange(events), 2)
        block = bootstrap_sigma(values.ravel(), groups, draws=300, seed=11)
        self.assertAlmostEqual(block["std_bootstrap_mean"], 0.03, delta=0.002)
        self.assertGreater(block["std_bootstrap_sd"], 1e-4)
        low, high = block["std_ci95"]
        self.assertLess(low, block["std_bootstrap_mean"])
        self.assertGreater(high, block["std_bootstrap_mean"])

    def test_mismatched_shapes_are_rejected(self):
        self.assertEqual(bootstrap_sigma(np.zeros(10), np.zeros(5)), {})


class LoadBlockTests(unittest.TestCase):
    def test_only_fully_matched_events_are_kept(self):
        import h5py
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pairs.h5"
            truth = np.zeros((4, 2, 4), dtype=np.float32)
            reco = np.zeros((4, 2, 4), dtype=np.float32)
            for index in range(4):
                truth[index] = np.array([four_vector(10.0, 0.2, 0.0), four_vector(9.0, -0.2, 3.0)])
                reco[index] = truth[index]
            with h5py.File(path, "w") as handle:
                group = handle.create_group("sample")
                group.create_dataset("truth", data=truth)
                group.create_dataset("reco", data=reco)
                group.create_dataset("match_status", data=np.array([0, 1, 0, 2], dtype=np.int8))
                group.create_dataset("extra_reco_muons", data=np.array([0, 0, 1, 0], dtype=np.int16))
            block = load_block(path, "sample")
            self.assertEqual(block["n_total"], 4)
            self.assertEqual(block["n_pairs"], 2)
            self.assertAlmostEqual(block["n_pairs"] / block["n_total"], 0.5)
            self.assertEqual(len(block["truth"]), 2)
            self.assertAlmostEqual(float(block["extra"].mean()), 0.5)


if __name__ == "__main__":
    unittest.main()
