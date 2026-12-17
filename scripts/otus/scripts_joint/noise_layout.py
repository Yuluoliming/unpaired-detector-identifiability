"""Read the injected noise sigma from a flow step's head, with the layout respected.

Why this module exists. The head's 18 rows are laid out `[mean(6), core(6), tail(6)]`,
and the mean and sigma blocks are PHYSICALLY REMOVED when they are not part of the
model - `_strip_head_mean_rows` and `_strip_head_sigma_rows` rebuild the Linear with
fewer rows, which is why the fix for the 2026-10-14 decoder defect was "absent, not
zero". So the offset to the central sigma rows is

    offset = 0 if the mean rows were stripped else 6
    offset = None if the sigma rows were stripped (the kernel is the whole amplitude)

and `forward` implements exactly that. Ten analysis scripts in this repository wrote
`response[:, :6]` instead, which is correct ONLY when the mean rows are gone. Measured
on the arms of this line, that is wrong for exactly two of them - `Run_H_kneeStd` and
`Run_H_kneeAmpMeanOn`, both of which keep an 18-row head - and correct for the rest,
because those carry 12 rows or an `nn.Identity` head. Nine of the ten scripts therefore
carried a latent error that happened never to fire, and two arms' published injected
sigmas are wrong.

This module is the single implementation. Import it rather than re-deriving the offset:

    from noise_layout import read_sigma, read_mean, injection_factor
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _row_layout(head) -> tuple[int, bool, bool]:
    """(available rows, mean stripped, sigma stripped) for a head."""
    if isinstance(head, torch.nn.Identity):
        return 0, True, True
    rows = int(getattr(head, "out_features", 0) or 0)
    mean_stripped = bool(getattr(head, "_mean_rows_stripped", 0))
    sigma_stripped = bool(getattr(head, "_sigma_rows_stripped", False))
    if rows == 0:
        weight = getattr(head, "weight", None)
        if weight is not None:
            rows = int(weight.shape[0])
    return rows, mean_stripped, sigma_stripped


def sigma_offset(head) -> int | None:
    """First column of the central sigma block, or None when it is absent.

    None means the sigma rows were stripped, so the central sigma is supplied entirely
    by the physics kernel and there is nothing to read from the head.
    """
    _rows, mean_stripped, sigma_stripped = _row_layout(head)
    if sigma_stripped:
        return None
    return 0 if mean_stripped else 6


def mean_offset(head) -> int | None:
    """First column of the mean block, or None when the mean rows are absent."""
    _rows, mean_stripped, _sigma_stripped = _row_layout(head)
    return None if mean_stripped else 0


def architecture_report(model) -> dict:
    """What each decoder step's head actually carries, per step.

    A head of `nn.Identity` with a kernel spec means the physics kernel IS the response:
    no learned mean and no learned amplitude. Reported explicitly so a step is never
    described as having a learnable part it does not have.
    """
    steps = []
    for index, step in enumerate(model.decoder.steps):
        head = step.head
        rows, mean_stripped, sigma_stripped = _row_layout(head)
        steps.append({
            "step": index,
            "head_type": type(head).__name__,
            "head_rows": rows,
            "mean_rows_stripped": mean_stripped,
            "sigma_rows_stripped": sigma_stripped,
            "sigma_offset": sigma_offset(head),
            "mean_offset": mean_offset(head),
            "noise_amplitude_mode": str(getattr(step, "noise_amplitude_mode", "")),
            "freeze_noise_amplitude": bool(getattr(step, "freeze_noise_amplitude", False)),
            "has_kernel_spec": getattr(step, "sigma_floor_spec", None) is not None,
        })
    return {"decoder_steps": steps}


def read_response(model, condition: torch.Tensor,
                  step_index: int = 0) -> torch.Tensor | None:
    """The head's raw output for one step, or None when the head is absent."""
    step = model.decoder.steps[step_index]
    if isinstance(step.head, torch.nn.Identity):
        return None
    return step.head(step.backbone(condition))


def read_sigma(step, coordinates: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
    """The central per-coordinate sigma this step injects, exactly as forward does.

    Mirrors the branches in `CylindricalFlowStep.forward`:
      * `kernel_trainable` -> `physics_floor * (1 + eps * tanh(core_raw))`;
      * `freeze_noise_amplitude` with a kernel spec -> `physics_floor`;
      * otherwise -> `max(softplus core rows, physics_floor)` when a kernel exists, or
        the softplus rows alone when it does not.
    """
    spec = getattr(step, "sigma_floor_spec", None)
    mode = str(getattr(step, "noise_amplitude_mode", ""))

    if spec is not None and mode == "kernel_trainable":
        core_raw = _core_rows(step, condition)
        if core_raw is None:
            raise RuntimeError(
                "noise_amplitude_mode='kernel_trainable' needs the head's sigma rows; "
                "they were stripped"
            )
        floor = step._sigma_floor(coordinates)
        return floor * (1.0 + float(step.amplitude_epsilon) * torch.tanh(core_raw))
    if spec is not None and bool(getattr(step, "freeze_noise_amplitude", False)):
        return step._sigma_floor(coordinates)

    core_raw = _core_rows(step, condition)
    if core_raw is None:
        # sigma rows stripped: the kernel supplies the amplitude outright
        return step._sigma_floor(coordinates)
    learned = (step.core_sigma_floors
               + F.softplus(core_raw) * step.core_sigma_scales)
    if spec is not None:
        return torch.maximum(learned, step._sigma_floor(coordinates))
    if getattr(step, "tail_sigma_floors", None) is not None:
        learned = learned + step.tail_sigma_floors
    return learned


def _core_rows(step, condition: torch.Tensor) -> torch.Tensor | None:
    """Columns `offset : offset+6` of the head output, or None if absent."""
    offset = sigma_offset(step.head)
    if offset is None or isinstance(step.head, torch.nn.Identity):
        return None
    response = step.head(step.backbone(condition))
    rows = int(response.shape[1])
    if offset + 6 > rows:
        raise RuntimeError(
            f"head emitted {rows} columns but the sigma block starts at {offset}; "
            "the head layout and the strip flags disagree"
        )
    return response[:, offset:offset + 6]


def injection_factor(step, coordinates: torch.Tensor,
                     condition: torch.Tensor) -> torch.Tensor:
    """`1 + eps * tanh(core)` when the amplitude is trainable, else ones.

    The factor the kernel tables were calibrated against. Read through the same offset
    logic, so it is correct for an 18-row head as well as a 12-row one.
    """
    core_raw = _core_rows(step, condition)
    if core_raw is None:
        return torch.ones(
            coordinates.shape[0], 6, dtype=coordinates.dtype, device=coordinates.device
        )
    return 1.0 + float(step.amplitude_epsilon) * torch.tanh(core_raw)
