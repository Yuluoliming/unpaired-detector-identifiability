"""Contract tests for the head-row layout (``scripts_joint/noise_layout.py``).

These exist because the same defect appeared in eleven files: a head's rows are
`[mean(6), core(6), tail(6)]` and the mean and sigma blocks are PHYSICALLY REMOVED when
they are not part of the model, so the central-sigma offset is
`0 if the mean rows were stripped else 6`. Writing `[:, :6]` is right only when the mean
is gone. Measured against the shared reader, that was wrong by a factor 44.0 for
`Run_H_kneeStd` and 2.06 for `Run_H_kneeAmpMeanOn`.

The tests pin the offset for every layout the project actually builds, and - the part that
matters - pin that reading a signal column does not silently return the mean.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint")):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from noise_layout import (  # noqa: E402
    _row_layout,
    architecture_report,
    injection_factor,
    mean_offset,
    read_sigma,
    sigma_offset,
)


def make_head(rows: int, *, mean_stripped: bool = False,
              sigma_stripped: bool = False) -> torch.nn.Module:
    """A Linear head with the strip markers the project sets, and a known layout."""
    head = torch.nn.Linear(4, rows)
    head._mean_rows_stripped = 6 if mean_stripped else 0
    head._sigma_rows_stripped = sigma_stripped
    with torch.no_grad():
        # row j gets a distinctive constant so a column mix-up is visible
        head.weight.fill_(0.0)
        head.bias.copy_(torch.arange(rows, dtype=torch.float32) + 1.0)
    return head


class OffsetTests(unittest.TestCase):
    def test_full_head_offsets_past_the_mean(self):
        head = make_head(18)
        self.assertEqual(sigma_offset(head), 6)
        self.assertEqual(mean_offset(head), 0)

    def test_mean_stripped_head_starts_with_sigma(self):
        head = make_head(12, mean_stripped=True)
        self.assertEqual(sigma_offset(head), 0)
        self.assertIsNone(mean_offset(head))

    def test_sigma_stripped_head_has_no_sigma_to_read(self):
        head = make_head(6, sigma_stripped=True)
        self.assertIsNone(sigma_offset(head))
        self.assertEqual(mean_offset(head), 0)

    def test_identity_head_has_neither(self):
        head = torch.nn.Identity()
        self.assertIsNone(sigma_offset(head))
        self.assertIsNone(mean_offset(head))
        self.assertEqual(_row_layout(head), (0, True, True))

    def test_a_12_row_head_is_the_case_where_the_old_code_was_right(self):
        """Documents why the defect stayed hidden: the stripped arms read correctly."""
        head = make_head(12, mean_stripped=True)
        response = head(torch.zeros(3, 4))
        old_read = response[:, :6]
        new_read = response[:, sigma_offset(head):sigma_offset(head) + 6]
        self.assertTrue(torch.equal(old_read, new_read))

    def test_an_18_row_head_is_the_case_where_it_was_wrong(self):
        """And this is the arm the defect actually corrupted."""
        head = make_head(18)
        response = head(torch.zeros(3, 4))
        old_read = response[:, :6]
        new_read = response[:, sigma_offset(head):sigma_offset(head) + 6]
        self.assertFalse(torch.allclose(old_read, new_read))
        # the old read returns exactly the MEAN rows
        self.assertTrue(torch.equal(old_read, response[:, mean_offset(head):mean_offset(head) + 6]))


class _StubStep(torch.nn.Module):
    """A step carrying the attributes `read_sigma` reads, with a kernel spec.

    `identity_head=True` builds the configuration the kernel-only arms actually use: a
    removed head, so the physics kernel IS the whole amplitude and there are no mean,
    sigma or tail rows to read.
    """

    def __init__(self, rows: int, *, mean_stripped: bool, amplitude: float,
                 trainable: bool, frozen: bool, identity_head: bool = False):
        super().__init__()
        self.head = (torch.nn.Identity() if identity_head
                     else make_head(rows, mean_stripped=mean_stripped))
        self.backbone = torch.nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.backbone.weight.copy_(torch.eye(4))
        self.amplitude_epsilon = 0.5
        self.noise_amplitude_mode = "kernel_trainable" if trainable else ""
        self.freeze_noise_amplitude = frozen
        self.sigma_floor_spec = {"tail_ratio": 0.25}
        self.core_sigma_floors = torch.zeros(6)
        self.core_sigma_scales = torch.ones(6)
        self._floor = amplitude

    def _sigma_floor(self, coordinates):
        return torch.full_like(coordinates, self._floor)


class ReadSigmaTests(unittest.TestCase):
    def _run(self, step, n: int = 5):
        coordinates = torch.zeros(n, 6)
        condition = torch.zeros(n, 4)
        return read_sigma(step, coordinates, condition)

    def test_kernel_trainable_reads_the_sigma_block_not_the_mean(self):
        """The 18-row case: the sigma must move with the sigma rows only."""
        step = _StubStep(18, mean_stripped=False, amplitude=0.01,
                         trainable=True, frozen=False)
        sigma = self._run(step)
        # tanh of the sigma block's distinctive bias, scaled by epsilon
        expected = 0.01 * (1.0 + 0.5 * torch.tanh(
            torch.arange(6, 12, dtype=torch.float32) + 1.0))
        for row in sigma:
            self.assertTrue(torch.allclose(row, expected, atol=1e-6),
                            msg=f"got {row.tolist()}, expected {expected.tolist()}")

    def test_frozen_amplitude_returns_the_physics_floor(self):
        step = _StubStep(18, mean_stripped=False, amplitude=0.037,
                         trainable=False, frozen=True)
        sigma = self._run(step)
        self.assertTrue(torch.allclose(sigma, torch.full_like(sigma, 0.037)))

    def test_a_stripped_sigma_block_falls_back_to_the_kernel(self):
        step = _StubStep(0, mean_stripped=True, amplitude=0.021,
                         trainable=False, frozen=True, identity_head=True)
        sigma = self._run(step)
        self.assertTrue(torch.allclose(sigma, torch.full_like(sigma, 0.021)))

    def test_injection_factor_is_one_when_there_is_no_head(self):
        step = _StubStep(0, mean_stripped=True, amplitude=0.02,
                         trainable=False, frozen=True, identity_head=True)
        factor = injection_factor(step, torch.zeros(4, 6), torch.zeros(4, 4))
        self.assertTrue(torch.allclose(factor, torch.ones_like(factor)))

    def test_injection_factor_is_bounded_by_epsilon(self):
        step = _StubStep(18, mean_stripped=False, amplitude=0.02,
                         trainable=True, frozen=False)
        factor = injection_factor(step, torch.zeros(4, 6), torch.zeros(4, 4))
        self.assertTrue(bool((factor >= 1.0 - step.amplitude_epsilon).all()))
        self.assertTrue(bool((factor <= 1.0 + step.amplitude_epsilon).all()))


class ArchitectureReportTests(unittest.TestCase):
    class _Model(torch.nn.Module):
        def __init__(self, steps):
            super().__init__()
            self.decoder = torch.nn.Module()
            self.decoder.steps = torch.nn.ModuleList(steps)

    def test_report_names_the_layout_of_every_step(self):
        model = self._Model([_StubStep(18, mean_stripped=False, amplitude=0.01,
                                       trainable=True, frozen=False),
                             _StubStep(12, mean_stripped=True, amplitude=0.01,
                                       trainable=True, frozen=False)])
        report = architecture_report(model)["decoder_steps"]
        self.assertEqual(report[0]["sigma_offset"], 6)
        self.assertEqual(report[1]["sigma_offset"], 0)
        self.assertFalse(report[0]["mean_rows_stripped"])
        self.assertTrue(report[1]["mean_rows_stripped"])


if __name__ == "__main__":
    unittest.main()
