"""Tests for the clamp-binding audit (scripts/paired/clamp_audit.py).

Pure and checkpoint-free: the audit helpers run on a tiny synthetic joint model,
and the pin/saturation statistics are exercised on synthetic arrays.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from clamp_audit import (  # noqa: E402
    LOGPT_COORDS,
    PIN_FRACTION,
    SATURATION_LEVEL,
    audit_region,
    cell_pin_fractions,
    clamp_edges_per_step,
    logpt_residual,
    per_step_mean_activation,
    pinned_fraction,
    saturation_pinned,
)
from joint_model import build_joint_autoencoder  # noqa: E402

MUON_MASS = 0.1056583755


def _model_config() -> dict:
    return {
        "hidden_dims": [16],
        "activation": "SiLU",
        "flow_steps": 2,
        "condition_features": [i for i in range(14) if i != 8],
        "condition_stats_max_events_per_region": 32,
        "mean_residual_limits": [0.35, 0.30, 0.25, 0.35, 0.30, 0.25],
        "core_sigma_floors": [0.001] * 6,
        "core_sigma_scales": [0.01] * 6,
        "tail_sigma_scales": [0.01] * 6,
        "core_log_sigma_bias": -5.0,
        "tail_log_sigma_bias": -6.0,
        "student_t_degrees_of_freedom": 4.0,
        "maximum_heavy_noise": 4.0,
        "daughter_masses": [MUON_MASS, MUON_MASS],
    }


def _pairs(n: int, mass: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    momentum = np.sqrt((mass / 2.0) ** 2 - MUON_MASS**2)
    phi = rng.uniform(-np.pi, np.pi, n)
    eta = rng.normal(0.0, 0.35, n)
    pt = momentum / np.cosh(eta)
    recoil_x = rng.normal(0.0, 0.02 * mass, n)
    recoil_y = rng.normal(0.0, 0.02 * mass, n)
    px1 = pt * np.cos(phi) + recoil_x / 2
    py1 = pt * np.sin(phi) + recoil_y / 2
    pz1 = pt * np.sinh(eta)
    px2 = -pt * np.cos(phi) + recoil_x / 2
    py2 = -pt * np.sin(phi) + recoil_y / 2
    pz2 = -pz1
    e1 = np.sqrt(px1**2 + py1**2 + pz1**2 + MUON_MASS**2)
    e2 = np.sqrt(px2**2 + py2**2 + pz2**2 + MUON_MASS**2)
    return np.stack([px1, py1, pz1, e1, px2, py2, pz2, e2], axis=1).astype(np.float32)


def _build_model():
    arrays = {
        "jpsi": {"x_train": _pairs(64, 3.0969, 1), "z_train": _pairs(64, 3.0969, 2)},
        "z": {"x_train": _pairs(64, 91.1876, 3), "z_train": _pairs(64, 91.1876, 4)},
    }
    model = build_joint_autoencoder(_model_config(), arrays, MUON_MASS,
                                    [MUON_MASS, MUON_MASS])
    model.decoder.set_noise_multipliers(0.0, 0.0)
    return model


class ClampAuditHelperTests(unittest.TestCase):
    def test_logpt_residual_is_zero_for_identical_pairs(self):
        truth = _pairs(30, 3.0969, 5).reshape(30, 2, 4)
        residual = logpt_residual(truth, truth)
        self.assertEqual(residual.shape, (30, 2))
        np.testing.assert_allclose(residual, 0.0, atol=1e-6)

    def test_pinned_fraction_threshold(self):
        edge = 0.35
        values = np.array([0.34, -0.34, 0.33, 0.1, -0.0, 0.4, -0.36])
        fraction, count, total = pinned_fraction(values, edge)
        # pinned: |v| >= 0.95 * 0.35 = 0.3325 -> 0.34, -0.34, 0.4, -0.36
        self.assertEqual(count, 4)
        self.assertEqual(total, 7)
        self.assertAlmostEqual(fraction, 4 / 7)
        self.assertEqual(pinned_fraction(np.array([]), edge)[0], 0.0)
        self.assertEqual(pinned_fraction(values, 0.0)[0], 0.0)

    def test_saturation_pinned_uses_the_unit_tanh_clamp(self):
        saturated = np.array([math.tanh(6.0), math.tanh(-6.0), math.tanh(0.5), 0.0])
        self.assertAlmostEqual(saturation_pinned(saturated), 0.5)
        self.assertEqual(PIN_FRACTION, SATURATION_LEVEL)  # the two 5% definitions align

    def test_cell_pin_fractions_shape_and_counts(self):
        abs_eta = np.array([0.2, 0.8, 0.8, 1.9, 0.2] * 400)
        pt = np.array([3.0, 6.0, 20.0, 3.0, 6.0] * 400)
        pinned = np.zeros_like(abs_eta, dtype=bool)
        pinned[::5] = True
        cells = cell_pin_fractions(abs_eta, pt, pinned)
        self.assertTrue(cells)
        for cell in cells.values():
            self.assertGreaterEqual(cell["n_muons"], 200)
            self.assertGreaterEqual(cell["pinned_fraction"], 0.0)
            self.assertLessEqual(cell["pinned_fraction"], 1.0)


class ClampAuditModelTests(unittest.TestCase):
    def test_clamp_edges_read_per_step_from_the_model(self):
        model = _build_model()
        limits = clamp_edges_per_step(model.decoder.steps)
        self.assertEqual(len(limits["per_step"]), 2)
        for edge in limits["per_step"]:
            self.assertAlmostEqual(edge[LOGPT_COORDS[0]], 0.35)
        self.assertAlmostEqual(limits["logpt_total"], 0.70)

    def test_per_step_activation_reproduces_the_zero_noise_decode(self):
        model = _build_model()
        truth = _pairs(40, 3.0969, 6)
        flat = truth.astype(np.float32)
        batch = torch.as_tensor(np.ascontiguousarray(flat))
        with torch.no_grad():
            decoded = model.decode(batch).numpy()
        steps = per_step_mean_activation(model.decoder, batch)
        self.assertEqual(len(steps), 2)
        total_delta = sum(s["delta_mean"] for s in steps)  # (N, 6) in cylindrical space
        # The decode residual in cylindrical coordinates must equal the recorded
        # mean deltas (zero noise -> the stochastic terms are zero).
        from cylindrical_flow import p4_to_cylindrical

        decoded_cyl = p4_to_cylindrical(torch.as_tensor(decoded)).numpy()
        truth_cyl = p4_to_cylindrical(batch).numpy()
        np.testing.assert_allclose(decoded_cyl - truth_cyl, total_delta, atol=1e-4)

    def test_audit_region_runs_and_respects_the_total_clamp(self):
        model = _build_model()
        truth = _pairs(60, 9.46, 7).reshape(60, 2, 4)
        limits = clamp_edges_per_step(model.decoder.steps)
        block, residual, saturation_steps = audit_region(model, truth, limits)
        self.assertEqual(block["n_pairs"], 60)
        self.assertEqual(block["n_muons"], 120)
        self.assertIn(block["verdict"], ("binding", "symptomatic"))
        self.assertIn(block["mechanism"], (
            "both", "neither", "pre-activation_saturation_only",
            "final_residual_pinning_only"))
        # tanh clamps each step, so the final residual cannot exceed the total.
        self.assertTrue((np.abs(residual) <= limits["logpt_total"] + 1e-4).all())
        self.assertEqual(len(saturation_steps), 2)
        self.assertTrue((np.abs(saturation_steps[0]) <= 1.0).all())
        self.assertTrue(0.0 <= block["final_residual"]["pinned_fraction"] <= 1.0)
        self.assertTrue(0.0 <= block["saturated_muon_fraction"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
