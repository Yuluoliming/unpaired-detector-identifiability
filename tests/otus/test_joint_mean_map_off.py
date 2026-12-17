"""Contract and behaviour tests for the mean-map-disabled ablation arm.

The ablation arm (``configs_joint/cms_Joint_runH_kneeStdMEANOFF.yaml``) exists
because the 2026-10-13 diagnosis measured that the trained J/psi mean map carries
a per-event conditional-mean error of ~21 reference sigmas while costing the
objective only ~2% of its learnable excess per sigma. These tests pin the
mechanism, not the physics: the mean rows of every decoder flow step must be
exactly zero, must stay zero through a backward pass and an optimizer step, must
survive a checkpoint save/restore cycle, and must not be silently enabled or
silently left frozen without the config declaring it.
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
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from cms_data import load_config  # noqa: E402
from joint_data import resolve_joint_config  # noqa: E402
from joint_model import (  # noqa: E402
    assert_mean_map_frozen_contract,
    assert_parameter_activity,
    build_joint_autoencoder,
    freeze_mean_head,
    frozen_mean_heads,
    head_mean_rows_stripped,
    inactive_parameters,
    mean_map_is_frozen,
    trainable_parameter_count,
    zero_frozen_mean_gradients,
)

MUON_MASS = 0.1056583755
MEAN_OFF_CONFIG = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\configs_joint") / "cms_Joint_runH_kneeStdMEANOFF.yaml"
BASELINE_CONFIG = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\configs_joint") / "cms_Joint_runH_kneeStd.yaml"


def _pairs(n: int, mass: float, seed: int) -> np.ndarray:
    """A dimuon four-vector block with the requested invariant mass."""
    rng = np.random.default_rng(seed)
    momentum = np.sqrt(max((mass / 2.0) ** 2 - MUON_MASS**2, 1e-6))
    phi = rng.uniform(-np.pi, np.pi, n)
    eta = rng.normal(0.0, 0.35, n)
    pt = momentum / np.cosh(eta)
    block = np.empty((n, 8), dtype=np.float32)
    for index, sign in enumerate((1.0, -1.0)):
        px = pt * np.cos(phi) * sign
        py = pt * np.sin(phi) * sign
        pz = pt * np.sinh(eta)
        energy = np.sqrt(px * px + py * py + pz * pz + MUON_MASS**2)
        block[:, 4 * index : 4 * index + 4] = np.stack([px, py, pz, energy], axis=1)
    return block


def _model_config(config_path: Path) -> dict:
    resolved = resolve_joint_config(load_config(config_path))
    return resolved["model"]


def _build(config_path: Path):
    model_config = _model_config(config_path)
    arrays = {
        "jpsi": {"x_train": _pairs(64, 3.0969, 1), "z_train": _pairs(64, 3.0969, 2)},
        "z": {"x_train": _pairs(64, 91.1876, 3), "z_train": _pairs(64, 91.1876, 4)},
    }
    model = build_joint_autoencoder(model_config, arrays, MUON_MASS, None)
    return model, model_config


class MeanMapFreezeTests(unittest.TestCase):
    def test_baseline_config_builds_an_unfrozen_mean_map(self):
        model, config = _build(BASELINE_CONFIG)
        self.assertFalse(bool(config.get("disable_mean_map", False)))
        self.assertFalse(mean_map_is_frozen(model))
        # The contract passes for a declared, unfrozen mean map.
        assert_mean_map_frozen_contract(model, {"model": config}, "baseline")

    def test_freeze_strips_the_mean_rows_and_touches_nothing_else(self):
        """The mean rows are REMOVED, not zeroed (changed 2026-10-14).

        Zeroing the weight row made `mean_raw = W[:6] @ hidden + b[:6]` an exact
        identity zero, which killed the gradient of the entire decoder trunk and
        left 406,016 parameters advertised as trainable while nothing could move
        them. Absence is the representation that cannot hide.
        """
        model, config = _build(BASELINE_CONFIG)
        before_weight = [step.head.weight.detach().clone() for step in model.decoder.steps]
        prior_encoder = {
            key: value.detach().clone() for key, value in model.encoder.state_dict().items()
        }
        frozen = freeze_mean_head(model)
        self.assertEqual(frozen, len(model.decoder.steps))
        self.assertTrue(mean_map_is_frozen(model))
        for step, weight in zip(model.decoder.steps, before_weight):
            head = step.head
            if isinstance(head, torch.nn.Identity):
                continue  # fully removed; checked in the ablation test below
            # Six rows gone: 18 -> 12, and the survivors are bit-identical.
            self.assertTrue(head_mean_rows_stripped(head))
            self.assertEqual(head.weight.shape[0], 12)
            self.assertTrue(torch.equal(head.weight, weight[6:]))
        # The encoder is a separate parameter set and must be untouched: pinning
        # one map must never silently freeze the other.
        for key, value in model.encoder.state_dict().items():
            self.assertTrue(torch.equal(value, prior_encoder[key]), msg=key)

    def test_mean_delta_is_exactly_zero_for_any_input(self):
        model, _config = _build(BASELINE_CONFIG)
        freeze_mean_head(model)
        values = torch.as_tensor(_pairs(8, 3.0969, 11), dtype=torch.float32)
        for step in model.decoder.steps:
            if isinstance(step.head, torch.nn.Identity):
                continue
            condition = model.decoder.condition(values)
            self.assertEqual(
                float(step.mean_delta_for(values, condition).abs().max().item()), 0.0
            )

    def test_ablation_removes_the_whole_decoder_parameter_set(self):
        """With the mean gone and the kernel supplying the noise, the decoder has
        no parameters at all. That is the honest statement, and it is structural:
        there is nothing left to be silently untrained."""
        model, _config = _build(MEAN_OFF_CONFIG)
        freeze_mean_head(model)
        self.assertEqual(sum(p.numel() for p in model.decoder.parameters()), 0)
        for step in model.decoder.steps:
            self.assertIsInstance(step.head, torch.nn.Identity)
            self.assertIsInstance(step.backbone, torch.nn.Identity)
        # Everything that remains is the encoder, and it is fully connected.
        self.assertEqual(
            sum(p.numel() for p in model.encoder.parameters()),
            sum(p.numel() for p in model.parameters()),
        )
        self.assertGreater(trainable_parameter_count(model), 0)
        # A decode still works: the physics kernel IS the response.
        values = torch.as_tensor(_pairs(16, 3.0969, 21), dtype=torch.float32)
        decoded = model.decode(values)
        self.assertEqual(tuple(decoded.shape), (16, 8))
        self.assertFalse(bool(torch.allclose(decoded, values)),
                         "a non-zero kernel must smear the input")

    def test_an_encoder_loss_now_reaches_every_trainable_parameter(self):
        """The guard that would have caught the 2026-10-14 defect on day one."""
        model, _config = _build(MEAN_OFF_CONFIG)
        freeze_mean_head(model)
        values = torch.as_tensor(_pairs(32, 3.0969, 21), dtype=torch.float32)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-2
        )
        before = model.encoder.steps[0].head.weight.detach().clone()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            latent = model.encode(values)
            torch.mean(latent**2).backward()
            report = assert_parameter_activity(model, context="unit-test")
            self.assertEqual(report["dead_trainable_tensors"], [])
            optimizer.step()
        self.assertFalse(torch.equal(model.encoder.steps[0].head.weight, before))

    def test_the_activity_guard_fails_on_a_dead_trainable_parameter(self):
        """A trainable tensor with no gradient must stop the run, not pass."""
        model, _config = _build(BASELINE_CONFIG)
        values = torch.as_tensor(_pairs(16, 3.0969, 21), dtype=torch.float32)
        model.zero_grad(set_to_none=True)
        torch.mean(model.encode(values) ** 2).backward()
        # The decoder never saw this loss, so its parameters look dead while still
        # being marked trainable - exactly the failure mode of 2026-10-14.
        with self.assertRaises(RuntimeError) as caught:
            assert_parameter_activity(model, context="dead-branch")
        self.assertIn("received no gradient", str(caught.exception))

    def test_freeze_survives_a_checkpoint_round_trip(self):
        """A stripped model must reload from its own checkpoint bit-for-bit.

        The freeze has to be applied BEFORE the restore, which is the order
        ``run_joint`` uses, because stripping changes the decoder's state_dict
        keys - that is the whole point of it.
        """
        from joint_trainer import _load_state

        model, _config = _build(BASELINE_CONFIG)
        freeze_mean_head(model)
        payload = {
            "model_state": {key: value.clone() for key, value in model.state_dict().items()}
        }
        restored, _config2 = _build(BASELINE_CONFIG)
        freeze_mean_head(restored)
        summary = _load_state(restored, payload["model_state"])
        self.assertEqual(summary["dropped"], 0, msg=summary)
        self.assertTrue(mean_map_is_frozen(restored))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]), msg=key)

    def test_a_pre_fix_checkpoint_still_loads_and_reports_what_it_dropped(self):
        """An 18-row-head checkpoint loads into a stripped model, audibly.

        Every checkpoint written before 2026-10-14 carries the mean rows and the
        decoder trunk. Those are exactly the tensors the model now declares
        unwanted, so they are dropped - and the count is returned so the drop is
        visible rather than silent.
        """
        from joint_trainer import _load_state

        legacy, _config = _build(BASELINE_CONFIG)  # unfrozen: the old layout
        payload = {key: value.clone() for key, value in legacy.state_dict().items()}
        model, _config2 = _build(BASELINE_CONFIG)
        freeze_mean_head(model)
        summary = _load_state(model, payload)
        self.assertGreater(summary["dropped"], 0)
        self.assertTrue(all(key.startswith("decoder.") for key in summary["dropped_keys"]))
        self.assertTrue(mean_map_is_frozen(model))

    def test_declared_contract_rejects_a_frozen_map_without_the_flag(self):
        model, config = _build(BASELINE_CONFIG)
        freeze_mean_head(model)
        with self.assertRaises(RuntimeError):
            assert_mean_map_frozen_contract(model, {"model": config}, "undeclared")

    def test_declared_contract_rejects_a_live_map_with_the_flag(self):
        model, config = _build(BASELINE_CONFIG)
        config = dict(config)
        config["disable_mean_map"] = True
        with self.assertRaises(RuntimeError):
            assert_mean_map_frozen_contract(model, {"model": config}, "declared-but-live")

    def test_ablation_config_declares_the_flag_and_nothing_else(self):
        baseline = _model_config(BASELINE_CONFIG)
        ablation = _model_config(MEAN_OFF_CONFIG)
        self.assertTrue(bool(ablation.get("disable_mean_map", False)))
        self.assertFalse(bool(baseline.get("disable_mean_map", False)))
        # One controlled change: every other model field must be inherited.
        differences = {
            key for key in set(baseline) | set(ablation) if baseline.get(key) != ablation.get(key)
        }
        self.assertEqual(differences, {"disable_mean_map"})
        # The stage schedule and loss coefficients are untouched.
        baseline_cfg = resolve_joint_config(load_config(BASELINE_CONFIG))
        ablation_cfg = resolve_joint_config(load_config(MEAN_OFF_CONFIG))
        for key in ("beta", "lamb", "tau", "epochs", "num_slices", "name"):
            self.assertEqual(
                [stage.get(key) for stage in baseline_cfg["stages"]],
                [stage.get(key) for stage in ablation_cfg["stages"]],
                msg=f"stage field {key} must be inherited unchanged",
            )

    def test_ablation_config_freezes_a_real_model(self):
        model, config = _build(MEAN_OFF_CONFIG)
        self.assertTrue(bool(config.get("disable_mean_map", False)))
        # The build helper does not freeze by itself; run_joint does.  Applying
        # the same helper here must satisfy the contract for this config.
        freeze_mean_head(model)
        assert_mean_map_frozen_contract(model, {"model": config}, "ablation")


if __name__ == "__main__":
    unittest.main()
