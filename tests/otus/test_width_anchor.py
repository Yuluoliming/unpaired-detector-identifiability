"""Contract tests for the self-derived width anchor (``scripts_joint/width_anchor.py``).

The point of the anchor is that every number in it is a measurement, so these
tests pin exactly that: the targets come from the measured widths through the
measured geometric factor, the loss is zero when the decoder matches, it moves
when the decoder does not, and it carries a gradient to the weights that produce
the amplitude.
"""

from __future__ import annotations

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
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from width_anchor import (  # noqa: E402
    ANCHOR_FACTOR,
    MEASURED_WITHIN_STD_GEV,
    RESONANCE_MASS_GEV,
    WidthAnchor,
    required_per_muon_sigma,
)


class TargetDerivationTests(unittest.TestCase):
    def test_target_is_the_relative_resolution_times_the_measured_factor(self):
        for region, within in MEASURED_WITHIN_STD_GEV.items():
            expected = ANCHOR_FACTOR * within / RESONANCE_MASS_GEV[region]
            self.assertAlmostEqual(
                required_per_muon_sigma(region), expected, places=12,
                msg=f"{region}: the target must be purely arithmetic on measurements",
            )

    def test_the_factor_reproduces_the_arm_that_is_known_correct(self):
        """The strongest available check on the factor.

        `Run_H_kneeAmp` is the hand-calibrated kernel, and
        `upsilon_component_response_test.py` measures its 1S peak at 0.995x CMS.
        It injects 0.012795 per muon at the Upsilon prior, so the derived target
        for that region must land on it. This pins the factor against an
        independent measurement rather than against itself.
        """
        injected_known_correct = 0.012795
        ratio = injected_known_correct / required_per_muon_sigma("upsilon1s")
        self.assertGreater(ratio, 0.95)
        self.assertLess(ratio, 1.05)

    def test_the_factor_agrees_with_the_independent_geometric_route(self):
        """The cross-check that refuted the functional-mismatch hypothesis.

        Section 1.57 measured a geometric factor on the paired bench as
        G = 0.705, i.e. an effective multiplier of 1/0.705 = 1.418. This constant
        is solved from a different measurement - the arm known to be correct - so
        agreement between the two is evidence that section 1.58's 1.39x peak was
        NOT caused by a mismatched target.
        """
        self.assertGreater(ANCHOR_FACTOR, 0.0)
        self.assertAlmostEqual(ANCHOR_FACTOR, 1 / 0.705, delta=0.05)

    def test_the_requirement_spreads_far_more_than_the_kernel_can(self):
        """The reason the anchor must be per-region rather than global."""
        targets = {region: required_per_muon_sigma(region) for region in MEASURED_WITHIN_STD_GEV}
        spread = max(targets.values()) / min(targets.values())
        self.assertGreater(spread, 3.5)

    def test_an_unknown_region_is_rejected(self):
        with self.assertRaises(KeyError):
            required_per_muon_sigma("not_a_region")


class _StubHead(torch.nn.Module):
    """Head whose output is exactly zero, so the injected sigma equals the floor.

    ``tanh(0) = 0`` and with a zero weight AND zero bias the pre-activation is
    identically zero for every condition, which makes the stub's amplitude exactly
    ``_StubStep._constant_floor``. That is what lets the tests assert an exact
    agreement rather than a tolerance.
    """

    def __init__(self, rows: int = 18):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(rows, 8))
        self.bias = torch.nn.Parameter(torch.zeros(rows))
        self._mean_rows_stripped = 0

    def forward(self, condition):
        return condition @ self.weight.t() + self.bias


class _StubStep(torch.nn.Module):
    """Minimal stand-in carrying the attributes ``injected_sigma`` reads."""

    def __init__(self, amplitude: float = 1e-2):
        super().__init__()
        self.head = _StubHead()
        # identity trunk: the head decides everything, which is all this stub
        # needs to exercise the amplitude path
        self.backbone = torch.nn.Identity()
        self.noise_amplitude_mode = "kernel_trainable"
        self.amplitude_epsilon = 0.5
        self.sigma_floor_spec = {"tail_ratio": 0.25}
        self.core_sigma_floors = torch.zeros(6)
        self.core_sigma_scales = torch.ones(6)
        self._constant_floor = amplitude

    def _sigma_floor(self, coordinates):
        return torch.full_like(coordinates, self._constant_floor)


class _StubModel(torch.nn.Module):
    def __init__(self, amplitude: float):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.steps = torch.nn.ModuleList([_StubStep(amplitude)])


class AnchorLossTests(unittest.TestCase):
    def _batch(self, n: int = 32):
        coordinates = torch.zeros(n, 6)
        condition = torch.randn(n, 8)
        return coordinates, condition

    def test_a_perfect_decoder_gives_zero_loss(self):
        """Amplitude set so that floor * (1 + eps*tanh(0)) equals the target."""
        target = required_per_muon_sigma("jpsi")
        # tanh(0) = 0, so the injected sigma is exactly the floor
        model = _StubModel(amplitude=target)
        anchor = WidthAnchor()
        loss, detail = anchor.loss(model, "jpsi", *self._batch())
        self.assertAlmostEqual(float(loss), 0.0, places=10)
        self.assertAlmostEqual(detail["target"], target, places=12)

    def test_a_doubled_amplitude_gives_a_positive_shift(self):
        target = required_per_muon_sigma("jpsi")
        model = _StubModel(amplitude=2.0 * target)
        anchor = WidthAnchor()
        loss, _ = anchor.loss(model, "jpsi", *self._batch())
        # The injected sigma is 2x the floor and tanh(0) = 0, so the whole
        # deviation is a constant log(2) in quadrature. Tolerance is 5 places
        # because the stub's floor is stored in float32, which puts ~3e-7 of
        # rounding on a value of 0.48.
        self.assertAlmostEqual(float(loss.detach()), float(np.log(2.0) ** 2), places=5)

    def test_the_loss_has_a_gradient_to_the_amplitude_head(self):
        model = _StubModel(amplitude=0.8 * required_per_muon_sigma("jpsi"))
        # give the head a non-zero weight so a gradient can exist at all: with an
        # all-zero head the pre-activation is independent of the weights and the
        # gradient would be zero for a structural reason, not a defect
        with torch.no_grad():
            model.decoder.steps[0].head.weight.normal_(0.0, 0.3)
        for parameter in model.parameters():
            parameter.grad = None
        anchor = WidthAnchor()
        loss, _ = anchor.loss(model, "jpsi", *self._batch())
        loss.backward()
        gradient = model.decoder.steps[0].head.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_the_target_is_region_dependent(self):
        anchor = WidthAnchor()
        model = _StubModel(amplitude=required_per_muon_sigma("jpsi"))
        jpsi_loss, _ = anchor.loss(model, "jpsi", *self._batch())
        z_loss, _ = anchor.loss(model, "z", *self._batch())
        self.assertAlmostEqual(float(jpsi_loss), 0.0, places=10)
        self.assertGreater(float(z_loss), 0.1)

    def test_an_unknown_region_is_rejected_at_loss_time(self):
        anchor = WidthAnchor()
        model = _StubModel(amplitude=1e-2)
        with self.assertRaises(KeyError):
            anchor.loss(model, "not_a_region", *self._batch())

    def test_weight_zero_means_the_caller_can_disable_it(self):
        """The anchor is opt-in, like every other loss weight in the project."""
        anchor = WidthAnchor(weight=0.0)
        self.assertEqual(anchor.weight, 0.0)


if __name__ == "__main__":
    unittest.main()
