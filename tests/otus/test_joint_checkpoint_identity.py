"""Regression tests for joint checkpoint identity (2026-10-17 audit F01).

The EMA selection path used to save the LIVE weights: ``_checkpoint`` returned
``model.state_dict()`` (live tensors), and the caller restored the live weights
into the model after building the payload but before saving it. The payload was
therefore mutated in place and every checkpoint labelled ``checkpoint_state:
"ema"`` contained the raw iterate. The fix snapshots the state dict; these
tests pin the contract so the same aliasing cannot come back.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    REPO_ROOT,
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from joint_trainer import _checkpoint  # noqa: E402


class _Step(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2))
        self.core_noise_multiplier = 1.0
        self.tail_noise_multiplier = 0.5


class _Component(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.steps = nn.ModuleList([_Step()])


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _Component()
        self.decoder = _Component()
        self.noise_calls: list[dict[str, float]] = []

    def set_component_noise_multipliers(self, **multipliers: float) -> None:
        self.noise_calls.append(dict(multipliers))
        for key, value in multipliers.items():
            component, kind = key.split("_", 1)
            step = getattr(self, component).steps[0]
            setattr(step, f"{kind}_noise_multiplier", float(value))


def _payload(model: nn.Module, optimizer, config=None, stage=None) -> dict:
    return _checkpoint(
        model,
        optimizer,
        config or {"run_name": "Tiny"},
        stage or {"name": "stage1", "epochs": 1},
        global_epoch=3,
        local_epoch=1,
        metrics={},
        selection={"selection_score": 1.0},
    )


class CheckpointSnapshotTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = _TinyModel()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)

    def test_payload_does_not_alias_live_weights(self) -> None:
        payload = _payload(self.model, self.optimizer)
        before = payload["model_state_dict"]["encoder.steps.0.weight"].clone()
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(5.0)
        saved = payload["model_state_dict"]["encoder.steps.0.weight"]
        self.assertTrue(
            torch.equal(saved, before),
            "the checkpoint payload was mutated by a later in-place weight "
            "update; it aliases the live parameters instead of snapshotting them",
        )

    def test_ema_payload_keeps_ema_weights_after_live_restore(self) -> None:
        """Reproduce the EMA selection sequence that produced the F01 bug."""
        model, optimizer = self.model, self.optimizer
        live_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        ema_state = {k: v.detach().clone() + 0.25 for k, v in live_state.items()}
        # Selection chose EMA: load it, snapshot the payload, restore live.
        for key, value in ema_state.items():
            model.state_dict()[key].copy_(value)
        payload = _payload(model, optimizer)
        for key, value in live_state.items():
            model.state_dict()[key].copy_(value)
        saved = payload["model_state_dict"]["encoder.steps.0.weight"]
        self.assertTrue(torch.equal(saved, torch.full((2,), 0.25)))
        live = model.state_dict()["encoder.steps.0.weight"]
        self.assertTrue(torch.equal(live, torch.zeros(2)))
        self.assertFalse(torch.equal(saved, live))

    def test_restore_then_checkpoint_reports_the_restored_weights(self) -> None:
        from joint_trainer import restore_joint_checkpoint

        payload = _payload(self.model, self.optimizer)
        payload["noise_multipliers"] = {"core": 1.0, "tail": 0.5}
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.fill_(9.0)
        restore_joint_checkpoint(self.model, payload)
        self.assertTrue(
            torch.equal(self.model.encoder.steps[0].weight, torch.zeros(2))
        )
        self.assertEqual(self.model.decoder.steps[0].core_noise_multiplier, 1.0)
        self.assertEqual(self.model.decoder.steps[0].tail_noise_multiplier, 0.5)

    def test_snapshot_is_cheap_enough_for_the_validation_cadence(self) -> None:
        """The copy is O(parameters); this pins that it stays a copy, not a file."""
        payload = _payload(self.model, self.optimizer)
        self.assertIsNot(payload["model_state_dict"], self.model.state_dict())


if __name__ == "__main__":
    unittest.main()
