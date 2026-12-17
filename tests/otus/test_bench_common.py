"""Contract tests for ``scripts_bench/bench_common.py``.

The known-K programme (docs/known_k_information_plan_2026-10-17.md) has one shared data
and metric contract. These tests pin the parts that a silent change would corrupt: the
grouped splits, the project's existing normalised-error definition (compared against the
committed ``encoder_inversion.json`` value), the canonical mass helper, the declared card
law, and the floor/gauge arithmetic.

Run: ``conda run --no-capture-output -n cms python -m unittest tests.test_bench_common -v``
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_bench")
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import bench_common as bc  # noqa: E402


class BenchCommonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.jpsi = bc.load_splits("jpsi")

    def test_split_sizes_and_grouped_disjointness(self) -> None:
        blocks = self.jpsi
        self.assertEqual(
            {name: block["n"] for name, block in blocks.items()},
            {"train": 6112, "val": 845, "test": 1728},
        )
        rows = [set(block["row_index"].tolist()) for block in blocks.values()]
        self.assertEqual(len(rows[0] & rows[1]) + len(rows[0] & rows[2]) + len(rows[1] & rows[2]), 0)
        # every retained event is matched and finite
        for block in blocks.values():
            self.assertTrue(np.isfinite(block["truth"]).all())
            self.assertTrue(np.isfinite(block["reco"]).all())

    def test_identity_reference_matches_committed_record(self) -> None:
        panel = bc.reference_panel(self.jpsi["train"], self.jpsi["test"])
        # outputs/cms_Joint/encoder_inversion/encoder_inversion.json, jpsi/BENCH/identity_error
        self.assertAlmostEqual(panel["identity"], 0.024869854105738446, places=12)
        self.assertEqual(panel["n_test"], 1728)
        # the mean predictor is "no better than nothing" = 1.0 by construction
        self.assertAlmostEqual(panel["mean_predictor"], 1.0, places=1)

    def test_normalised_error_hand_value(self) -> None:
        target = np.array([[0.0, 1.0], [2.0, 3.0]])
        scale = np.array([1.0, 2.0])
        prediction = target + np.array([[1.0, -2.0], [-1.0, 0.0]])
        expected = np.sqrt(np.mean(np.array([[1.0, -1.0], [-1.0, 0.0]]) ** 2))
        self.assertAlmostEqual(bc.normalised_error(prediction, target, scale), expected, places=14)

    def test_mass_helper_is_the_canonical_stable_form(self) -> None:
        truth = self.jpsi["test"]["truth"][:50]
        stable = bc.mass_of(truth)
        p1 = np.linalg.norm(truth[:, 0:3], axis=1)
        p2 = np.linalg.norm(truth[:, 4:7], axis=1)
        e1 = np.sqrt(p1 ** 2 + bc.MUON_MASS_GEV ** 2)
        e2 = np.sqrt(p2 ** 2 + bc.MUON_MASS_GEV ** 2)
        total = truth[:, 0:3] + truth[:, 4:7]
        direct = np.sqrt(np.maximum((e1 + e2) ** 2 - (total ** 2).sum(axis=1), 0.0))
        np.testing.assert_allclose(stable, direct, rtol=0.0, atol=1e-9)

    def test_card_law_matches_the_declared_form(self) -> None:
        eta = np.array([0.2, 1.0, 2.0])
        pt = np.array([5.0, 40.0, 4.6])
        expected = np.array([
            np.sqrt(np.log1p(0.010 ** 2 + (1.0e-4 * 5.0) ** 2)),
            np.sqrt(np.log1p(0.015 ** 2 + (1.5e-4 * 40.0) ** 2)),
            np.sqrt(np.log1p(0.025 ** 2 + (3.5e-4 * 4.6) ** 2)),
        ])
        np.testing.assert_allclose(bc.card_sigma_logpt(eta, pt), expected, rtol=0.0, atol=1e-15)

    def test_w1_and_ks_known_values(self) -> None:
        rng = np.random.default_rng(3)
        self.assertAlmostEqual(bc.w1_1d(rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)), 0.0, places=0)
        self.assertGreater(bc.w1_1d(rng.normal(0, 1, 5000), rng.normal(1, 1, 5000)), 0.9)
        self.assertAlmostEqual(bc.ks_1d(np.arange(1000.0), np.arange(1000.0)), 0.0, places=12)
        self.assertAlmostEqual(
            bc.ks_1d(np.zeros(1000), np.ones(1000)), 1.0, places=12
        )
        # unequal counts are handled: W1 of two identical distributions is 0
        self.assertAlmostEqual(
            bc.w1_1d(rng.normal(0, 1, 300), rng.normal(0, 1, 700)), 0.0, places=0
        )

    def test_floor_and_gauge_arithmetic(self) -> None:
        rng = np.random.default_rng(0)
        sample = rng.normal(0.0, 1.0, 4000)
        floor = bc.finite_sample_floor(sample, seed=1)
        self.assertGreater(floor, 0.0)
        self.assertLess(floor, 0.05 * np.std(sample))
        # identity sits at gauge 1 by definition; a zero-error model sits at gauge 0
        self.assertAlmostEqual(bc.gauge(0.5, 0.5, floor), 1.0, places=12)
        self.assertAlmostEqual(bc.gauge(floor, 0.5, floor), 0.0, places=12)

    def test_standardizer_roundtrip_and_subsample_determinism(self) -> None:
        values = np.array([[1.0, -2.0], [3.0, 4.0], [5.0, 6.0]])
        scaler = bc.Standardizer.fit(values)
        np.testing.assert_allclose(
            scaler.inverse(scaler.transform(values)), values, rtol=0.0, atol=1e-12
        )
        a = np.arange(20.0)
        first = bc.subsample(a, n=5, seed=7)[0]
        second = bc.subsample(a, n=5, seed=7)[0]
        np.testing.assert_array_equal(first, second)

    def test_replay_loader_contract(self) -> None:
        replay = bc.load_replay("jpsi")
        self.assertEqual(replay["reco"].shape, (64, 200, 8))
        self.assertEqual(replay["status"].shape, (64, 200))
        mask = bc.replay_matched_mask(replay)
        self.assertEqual(mask.shape, (64, 200))
        self.assertEqual(mask.dtype, np.dtype("bool"))
        self.assertGreater(float(mask.mean()), 0.8)
        self.assertEqual(len(replay["truth"]), 200)


if __name__ == "__main__":
    unittest.main()
