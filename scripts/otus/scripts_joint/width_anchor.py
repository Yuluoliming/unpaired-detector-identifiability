"""The self-derived width anchor: a per-event constraint with nothing typed in.

Why this module exists
----------------------
The response channel's amplitude has been a hand calibration (memory sections
1.42-1.53): a number solved outside training and written into the kernel tables.
Every attempt to let the marginal objective learn it instead has failed - it
walked to 0.866x and saturated (1.48) - and every attempt to score it with a
proper rule has been inert, because the score's relative floor sat 100-1000x
above the model's actual sigma (1.56).

This module supplies the missing quantity in intrinsic units, and it does so
without a new constant:

    sigma_l_required(region) = within_std(region) / F

* ``within_std`` is the project's own measured per-event decoded-mass width for
  that region (a data-side measurement, in ``response_scorecard``/``noise_budget``);
* ``F`` is the factor converting a per-muon log-pT resolution into the peak width
  the same response delivers. It was MEASURED on the real prior by sweeping the
  decoder's own amplitude (`injected_to_peak_map.py`), not derived analytically:
  peak ~= F * injected with F = 6.31 and an rms residual of 1.78 MeV over a factor
  7 in amplitude. Section 1.58's failure - the anchor binding correctly while
  delivering a 1S peak 39 % too wide - was traced to using the wrong factor
  (G = 0.705, which links a per-muon resolution to a *robust* mass width) instead
  of this one, which links it to the *Gaussian-equivalent peak* width, i.e. the
  quantity CMS reports and the experiment measures.
* ``mass`` is not needed: `within_std` is already a width in GeV and F carries the
  whole conversion.

Measured targets: J/psi 0.003776, Z 0.457371, Upsilon(1S) 0.013387. Note that the
REQUIREMENT varies by 121x across those scales while the kernel's amplitude law
supplies a much narrower range, so the anchor is applied per region and per event
and carries no global constant at all.

Cross-check on the arm that is known to be correct: `Run_H_kneeAmp` (the hand
calibrated kernel) injects 0.012795 at the Upsilon prior, which is a ratio of
0.956 to the corrected target - consistent with its measured peak of 0.995x CMS.

The loss
--------
``mean( (log injected_sigma - log target)^2 )`` over the decoded events and the
coordinates the action shares, with the injected sigma taken from the same
forward pass the rest of the loss uses. Log space because the quantity is a
scale.
"""

from __future__ import annotations

import math

import numpy as np
import torch

try:
    from .noise_layout import read_sigma
except ImportError:  # scripts_joint/ added directly to sys.path
    from noise_layout import read_sigma


# The dimensionless factor converting a RELATIVE resolution into a per-muon
# log-pT sigma:
#
#     sigma_l_required(region) = ANCHOR_FACTOR * within_std(region) / mass(region)
#
# Solved from the arm that is known to be correct rather than derived: Run_H_kneeAmp
# (the hand-calibrated kernel, 1S peak 0.995x CMS) injects 0.012795 per muon at the
# Upsilon prior, and peak/mass there is 0.008923, giving
#
#     ANCHOR_FACTOR = 0.012795 / 0.008923 = 1.434.
#
# The form must include the mass: an earlier version used `within_std / F` with a
# dimensional F = 6.31 measured at the Upsilon prior, which gave the Z region a
# target of 0.457 (a 46 % per-muon resolution) and collapsed the Z ratio to 0.136.
# The relative form is the one that carries across scales.
#
# NOTE ON WHAT THIS REPLACES. Section 1.57 used the geometrically measured
# G = 0.705, i.e. an effective factor of 1/0.705 = 1.418, and this constant is
# 1.434 - a 1 % difference. So the functional-mismatch hypothesis of section 1.58
# is REFUTED: the old factor was already right, and the 1.39x peak delivered by the
# anchor arm at weight 20 was not caused by the target. The target and the delivered
# response agree to ~1 %, which means whatever drove the anchor arm to inject 0.0175
# at the Upsilon scale did so through the co-trained shared parameters, not through
# a mis-stated target.
ANCHOR_FACTOR = 1.434

# The project's own measured per-event decoded-mass widths, in GeV. These are
# readings, not choices: `response_scorecard.py` computes `within_std_median_gev`
# for every region, and `noise_budget.json` records the same quantity.
MEASURED_WITHIN_STD_GEV = {
    "jpsi": 0.023810,
    "z": 2.884,
    "upsilon1s": 0.084416,
}
RESONANCE_MASS_GEV = {"jpsi": 3.0969, "z": 91.1876, "upsilon1s": 9.4603}

# The coordinates the noise action actually moves. The response does not touch
# eta or phi (their learned sigmas are driven to ~0 by training), so the anchor
# constrains the log-pT coordinates only.
_ACTION_COORDINATES = (0, 3)


def required_per_muon_sigma(region: str, *,
                            within_std_gev: float | None = None,
                            mass_gev: float | None = None,
                            anchor_factor: float = ANCHOR_FACTOR) -> float:
    """The per-muon log-pT resolution a region's relative resolution implies.

    ``sigma_l = A * within_std / mass`` with `A` a single measured dimensionless
    constant. Both the width and the mass are measurements.
    """
    within = (MEASURED_WITHIN_STD_GEV.get(region) if within_std_gev is None
              else float(within_std_gev))
    mass = (RESONANCE_MASS_GEV.get(region) if mass_gev is None else float(mass_gev))
    if within is None or mass is None:
        raise KeyError(f"no measured width or mass for region {region!r}")
    if mass <= 0.0 or anchor_factor <= 0.0:
        raise ValueError("mass and anchor_factor must be positive")
    return float(anchor_factor) * float(within) / float(mass)


class WidthAnchor:
    """Per-event, per-region anchor on the decoder's injected noise amplitude.

    ``capture`` is not needed: the target is derived from measurements at
    construction, so the object is stateless with respect to the model.
    """

    def __init__(self, *, weight: float = 0.0, anchor_factor: float = ANCHOR_FACTOR,
                 within_std_gev: dict[str, float] | None = None,
                 mass_gev: dict[str, float] | None = None,
                 epsilon: float = 1e-12):
        self.weight = float(weight)
        self.anchor_factor = float(anchor_factor)
        self.within = dict(MEASURED_WITHIN_STD_GEV if within_std_gev is None
                           else within_std_gev)
        self.masses = dict(RESONANCE_MASS_GEV if mass_gev is None else mass_gev)
        self.epsilon = float(epsilon)
        self.targets = {
            region: required_per_muon_sigma(
                region,
                within_std_gev=self.within.get(region),
                mass_gev=self.masses.get(region),
                anchor_factor=self.anchor_factor,
            )
            for region in self.within
            if region in self.masses
        }
        self.last_detail: dict[str, float] = {}

    # -- the sigma the decoder actually injects -------------------------------
    @staticmethod
    def injected_sigma(step, coordinates: torch.Tensor,
                       condition: torch.Tensor) -> torch.Tensor:
        """The per-muon log-pT sigma this step injects, as the forward uses it.

        Mirrors ``CylindricalFlowStep.forward`` rather than calling hooks, so it
        is usable inside a training step where the graph must stay attached.
        """
        # Delegated to noise_layout.read_sigma, the single implementation of the head
        # layout [mean(6), core(6), tail(6)] with the strip flags respected. The offset
        # here was an inverted copy of that logic before 2026-10-15 and read the MEAN
        # rows for any arm that keeps an 18-row head.
        return read_sigma(step, coordinates, condition)

    def loss(self, model, region: str, coordinates: torch.Tensor | None = None,
             condition: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, float]]:
        """Penalise the RMS of the injected sigma against the derived target.

        WHY THE RMS AND NOT THE PER-EVENT MEAN. Sections 1.58-1.59 measured which
        functional of the injected amplitude predicts the delivered peak, on two
        arms whose peaks are known independently:

            arm                mean/target   RMS/target   measured peak / CMS
            kneeAmp (correct)     0.706        0.998          0.995
            anchor w = 20         0.969        1.371          1.392

        The RMS tracks the peak to 1 %; the mean is uncorrelated with it and even
        moves the wrong way. So the anchor must constrain the batch RMS, which is
        what the peak is a function of, rather than the arithmetic mean of the
        per-event sigmas - the mistake that let the weight-20 arm report success
        (ratio 0.985) while delivering a peak 39 % too wide.

        With no ``coordinates``/``condition`` given, the step's own cached inputs
        from its most recent forward are used, so the anchor can be evaluated
        during training without a second pass (``CylindricalFlowStep.forward``
        caches them as ``last_coordinates``/``last_condition``).

        Returns the RAW log-squared deviation (not multiplied by the weight); the
        caller applies ``weight``, as the rest of the loss does.
        """
        target = self.targets.get(region)
        if target is None:
            raise KeyError(f"WidthAnchor has no target for region {region!r}")
        total = None
        per_step: dict[str, float] = {}
        step_rms: list[float] = []
        for index, step in enumerate(model.decoder.steps):
            coords = coordinates if coordinates is not None else getattr(
                step, "last_coordinates", None)
            cond = condition if condition is not None else getattr(
                step, "last_condition", None)
            if coords is None or cond is None:
                raise RuntimeError(
                    "WidthAnchor.loss needs coordinates and condition, or a step "
                    "that has already run a forward pass (last_coordinates/"
                    "last_condition are unset)"
                )
            sigma = self.injected_sigma(step, coords, cond)
            # only the log-pT coordinates carry the action
            selected = sigma[:, sorted(_ACTION_COORDINATES)]
            # batch RMS per coordinate, then the mean over coordinates: the
            # functional that the delivered peak is measured to follow
            rms = torch.sqrt(torch.mean(selected * selected, dim=0) + self.epsilon)
            ratio = torch.log(rms) - math.log(target)
            step_value = torch.mean(ratio * ratio)
            per_step[f"step{index}"] = float(step_value.detach().cpu())
            step_rms.append(float(rms.mean().detach().cpu()))
            total = step_value if total is None else total + step_value
        if total is None:
            raise RuntimeError("WidthAnchor found no decoder steps")
        count = max(len(model.decoder.steps), 1)
        value = total / count
        combined = float(np.sqrt(sum(value ** 2 for value in step_rms))) if step_rms else 0.0
        self.last_detail = {**per_step, "target": target,
                            "injected_rms": combined,
                            "ratio": combined / target if target else 0.0,
                            "mean": float(value.detach().cpu())}
        return value, self.last_detail
