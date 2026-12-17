"""Parity tests for the eval readers touched by the phase-2 fixes.

Covers, with synthetic data only (no GPU, no data files, no run directories):

* F03 - `score_paired_closure` uses the canonical `decode_prior.load_frozen_model`;
  a checkpoint trained under a declared head-strip loads exactly through the
  canonical loader and FAILS through a naive rebuild without `apply_declared_strips`.
* F06 - `response_scorecard.reference_from_arrays` returns exactly the numbers of
  `fixed_z_noise_budget.compute_data_reference`, so re-using the single already-
  loaded region cache cannot move the reference; and `d3b_readout_probe.matrix_stats`
  gives identical statistics from one deterministic draw and its duplicated
  two-draw form (the `draws=1` speed fix).
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (
    REPO_ROOT,
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import d3b_readout_probe as d3b  # noqa: E402
import decode_prior  # noqa: E402
import fixed_z_noise_budget as fixed_z  # noqa: E402
import joint_trainer  # noqa: E402
import response_scorecard  # noqa: E402
import score_paired_closure  # noqa: E402
from joint_model import JointDimuonAutoencoder, apply_declared_strips  # noqa: E402


def _tiny_model_config(*, disable_mean_map: bool) -> dict:
    return {
        "activation": "Tanh",
        "hidden_dims": [8],
        "flow_steps": 1,
        "mean_residual_limits": [0.5] * 6,
        "core_sigma_floors": [0.001] * 6,
        "core_sigma_scales": [0.08] * 6,
        "tail_sigma_scales": [0.08] * 6,
        "core_log_sigma_bias": -7.0,
        "tail_log_sigma_bias": -8.0,
        "student_t_degrees_of_freedom": 8.0,
        "maximum_heavy_noise": 5.0,
        "disable_mean_map": bool(disable_mean_map),
        "mean_mode": "neural",
        "daughter_masses": [0.1056583755, 0.1056583755],
    }


def _build_tiny_model(config: dict) -> JointDimuonAutoencoder:
    indices = (0, 1)
    stats = (np.zeros(2, dtype=np.float32), np.ones(2, dtype=np.float32))
    return JointDimuonAutoencoder(
        stats,
        stats,
        indices,
        config,
        0.1056583755,
        config["daughter_masses"],
    )


def _write_stripped_checkpoint(path: Path) -> dict:
    """A checkpoint trained under `disable_mean_map` (decoder mean rows removed)."""
    config = _tiny_model_config(disable_mean_map=True)
    torch.manual_seed(7)
    model = _build_tiny_model(config)
    stripped = apply_declared_strips(model, {"model": config})
    if stripped == 0:
        raise AssertionError("fixture did not strip any head")
    payload = {
        "model_state_dict": model.state_dict(),
        "config": {
            "model": config,
            "muon_mass_gev": 0.1056583755,
            "daughter_masses": config["daughter_masses"],
        },
        "noise_multipliers": {
            "core": 0.0,
            "tail": 0.0,
            "encoder_core": 0.0,
            "encoder_tail": 0.0,
            "decoder_core": 0.0,
            "decoder_tail": 0.0,
        },
        "global_epoch": 20,
        "stage": {"name": "stage1"},
    }
    torch.save(payload, path)
    return payload


class CanonicalLoaderParityTests(unittest.TestCase):
    def test_score_paired_closure_imports_the_canonical_loader(self):
        self.assertIs(
            score_paired_closure.load_frozen_model, decode_prior.load_frozen_model
        )

    def test_stripped_checkpoint_round_trips_only_through_the_canonical_loader(self):
        with tempfile.TemporaryDirectory() as raw:
            checkpoint_path = Path(raw) / "stripped.pt"
            payload = _write_stripped_checkpoint(checkpoint_path)

            # Canonical loader: strips first, then restores -> exact state dict.
            model, checkpoint, config = decode_prior.load_frozen_model(
                checkpoint_path, torch.device("cpu")
            )
            self.assertEqual(config["model"]["disable_mean_map"], True)
            restored = model.state_dict()
            saved = payload["model_state_dict"]
            self.assertEqual(set(restored), set(saved))
            for key in saved:
                self.assertTrue(
                    torch.equal(restored[key], saved[key]), msg=f"tensor mismatch: {key}"
                )
            self.assertEqual(model.decoder.steps[0].head.out_features, 12)
            self.assertEqual(model.encoder.steps[0].head.out_features, 18)

            # A naive rebuild without apply_declared_strips cannot take the checkpoint.
            naive = _build_tiny_model(_tiny_model_config(disable_mean_map=True))
            with self.assertRaises(RuntimeError):
                joint_trainer.restore_joint_checkpoint(naive, payload)


def _synthetic_arrays() -> dict:
    rng = np.random.default_rng(3)

    def pairs(count: int) -> np.ndarray:
        pt = rng.uniform(3.0, 20.0, size=count)
        phi = rng.uniform(-np.pi, np.pi, size=count)
        eta = rng.uniform(-2.0, 2.0, size=count)
        px = pt * np.cos(phi)
        py = pt * np.sin(phi)
        pz = pt * np.sinh(eta)
        energy = np.sqrt(px**2 + py**2 + pz**2 + 0.1056583755**2)
        values = np.stack([px, py, pz, energy], axis=1)
        return np.concatenate([values, values], axis=1).astype(np.float32)

    return {
        "jpsi": {"x_test": pairs(4000), "z_test": pairs(1500)},
        "z": {"x_test": pairs(4000), "z_test": pairs(1500)},
    }


class ReferenceReuseParityTests(unittest.TestCase):
    def test_reference_from_arrays_matches_compute_data_reference(self):
        arrays = _synthetic_arrays()
        with mock.patch.object(
            fixed_z, "load_reference_cluster_arrays", return_value=arrays
        ):
            expected = fixed_z.compute_data_reference(Path("synthetic.pt"))
        got = response_scorecard.reference_from_arrays(arrays)
        self.assertEqual(got, expected)


class DeterministicDrawParityTests(unittest.TestCase):
    def test_one_draw_and_duplicated_draw_columns_have_identical_statistics(self):
        rng = np.random.default_rng(11)
        column = rng.normal(3.1, 0.03, size=500)
        one = d3b.matrix_stats(column[:, None])
        two = d3b.matrix_stats(np.repeat(column[:, None], 2, axis=1))
        for key in (
            "ensemble_mean_gev",
            "ensemble_std_gev",
            "ensemble_robust_half_width_gev",
            "across_std_gev",
            "across_robust_half_width_gev",
            "within_std_median_gev",
            "within_robust_median_gev",
            "within_variance_mean_gev2",
            "noise_variance_fraction",
        ):
            self.assertAlmostEqual(one[key], two[key], places=12, msg=key)
        self.assertTrue(one["deterministic_map"])
        self.assertTrue(two["deterministic_map"])


if __name__ == "__main__":
    unittest.main()
