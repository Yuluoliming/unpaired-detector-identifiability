"""Contract tests for the Run J structured amplitude and paired calibration.

Two config-gated features are pinned here, both OFF by default and both
implemented for plan A2 of the known-K information programme
(docs/known_k_information_2026-10-17.md sections 6.6-6.7; memory.md section
1.74):

1. ``noise_amplitude_mode: structured_scale`` - the decoder's core amplitude
   becomes ``scale * kernel_floor(eta, pT)``. ``scale`` is one trainable scalar
   (or one per |eta| bin, the kernel's own bins) initialised at the DECLARED
   calibration (1.10), with an optional clamp. With the shipped kernel tables as
   the floor, that reproduces the frozen ``Run_H_kneeAmp`` kernel numerically at
   initialisation, so the only controlled change versus that arm is that the
   number is trainable.
2. ``paired_calibration`` - a config-gated paired reconstruction term on an
   external paired sample, with the scientific form ``lognormal_logpt`` (the
   Q5/Q7 bench NLL, which identifies the amplitude) and the ``mse`` form kept as
   a machinery/data-path test (an MSE against a stochastic decoder does not
   identify sigma).

The last group of tests pins the legacy paths: a frozen-kernel decode and a
``kernel_trainable`` decode are compared against references captured BEFORE the
2026-10-18 changes, so a regression in the existing configs fails here.
"""

from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import torch

try:
    import h5py
except ImportError:  # pragma: no cover - h5py is a hard dependency of the env
    h5py = None


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from cms_data import load_config  # noqa: E402
from cylindrical_flow import CylindricalFlowStep, p4_to_cylindrical  # noqa: E402
from joint_data import resolve_joint_config  # noqa: E402
from joint_metrics import set_noise_multipliers  # noqa: E402
from joint_model import (  # noqa: E402
    assert_parameter_activity,
    assert_structured_scale_contract,
    build_joint_autoencoder,
    apply_declared_strips,
    declared_amplitude_modes,
    freeze_mean_head,
    mean_map_is_frozen,
    structured_scale_parameters,
    structured_scale_report,
    trainable_parameter_count,
)
from joint_trainer import (  # noqa: E402
    PairedCalibration,
    _deterministic_decode,
    _load_state,
    build_paired_calibration,
    injected_per_muon_sigma,
    lognormal_logpt_nll,
    load_paired_calibration_pairs,
    train_joint_epoch,
    validate_paired_calibration_config,
)
from loss import CmsJpsiDoubleMuonLossFactory  # noqa: E402
from run_joint import available_runs, resolve_run, width_anchor_preflight  # noqa: E402


MUON_MASS = 0.1056583755
CONFIG_DIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\configs_joint")
STRUCT_CONFIG = CONFIG_DIR / "cms_Joint_Run_J_structscale.yaml"
ANCHOR_CONFIG = CONFIG_DIR / "cms_Joint_Run_J_structscale_anchor.yaml"
PAIRED_CONFIG = CONFIG_DIR / "cms_Joint_Run_J_structscale_paired.yaml"
MEANOFF_CONFIG = CONFIG_DIR / "cms_Joint_runH_kneeStdMEANOFF.yaml"
KNEEAMP_CONFIG = CONFIG_DIR / "cms_Joint_runH_kneeAmp.yaml"
KNEEAMP_TRAIN_CONFIG = CONFIG_DIR / "cms_Joint_runH_kneeAmpTrain.yaml"

# The derived per-muon log-pT anchor targets (width_anchor.py: A=1.434 times the
# measured within-std width divided by the resonance mass). These are readings,
# not choices: A is solved from Run_H_kneeAmp and the widths/masses are measured.
_ANCHOR_TARGETS = {
    "jpsi": 0.011025070231521843,
    "z": 0.045353271716768506,
}

# References captured on 2026-10-18 BEFORE the structured-scale / paired
# implementation landed (this machine, CPU, torch.manual_seed as below). They
# exist so "existing configs are unchanged" is a measurement, not a promise.
_MEANOFF_GOLDEN_DECODE_SHA256 = (
    "11c14800dc015755dd4606d9d01d1076cd4ddc1d158e9194f35a097457bf2415"
)
_KNEEAMP_GOLDEN_SUMMARY = (
    2.1045002937316895,
    3.843318223953247,
    11.607168197631836,
    5.6148505210876465,
)
_KNEEAMP_TRAIN_GOLDEN_SUMMARY = (
    2.1044983863830566,
    3.8433072566986084,
    11.605939865112305,
    1.0019348859786987,
    0.004053679294884205,
)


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


def _fixed_pairs(n: int) -> np.ndarray:
    """Deterministic (no RNG) pair block used by the pre-change reference tests."""
    idx = np.arange(n, dtype=np.float64)
    pt = 3.0 + 0.35 * idx
    eta = -0.9 + 0.12 * idx
    phi = -2.6 + 0.33 * idx
    block = np.empty((n, 8), dtype=np.float32)
    for index, (scale, offset) in enumerate(((1.0, 0.0), (0.8, 0.17))):
        px = scale * pt * np.cos(phi + offset)
        py = scale * pt * np.sin(phi + offset)
        pz = scale * pt * np.sinh(eta - 0.1 * index)
        energy = np.sqrt(px * px + py * py + pz * pz + MUON_MASS**2)
        block[:, 4 * index : 4 * index + 4] = np.stack(
            [px, py, pz, energy], axis=1
        )
    return block


def _golden_arrays() -> dict:
    """The exact arrays the pre-change references were measured with."""
    train = _fixed_pairs(64)
    return {
        "jpsi": {"x_train": train, "z_train": train},
        "z": {"x_train": train, "z_train": train},
    }


def _arrays(n: int = 64) -> dict:
    return {
        "jpsi": {"x_train": _pairs(n, 3.0969, 1), "z_train": _pairs(n, 3.0969, 2)},
        "z": {"x_train": _pairs(n, 91.1876, 3), "z_train": _pairs(n, 91.1876, 4)},
    }


def _resolved(config_path: Path) -> dict:
    return resolve_joint_config(load_config(config_path))


def _build(config_path: Path, *, arrays: dict | None = None, strip: bool = True,
           model_config: dict | None = None):
    resolved = _resolved(config_path)
    config_to_use = model_config if model_config is not None else resolved["model"]
    arrays = arrays if arrays is not None else _arrays()
    model = build_joint_autoencoder(config_to_use, arrays, MUON_MASS, None)
    if strip:
        apply_declared_strips(model, {"model": config_to_use})
    return model, resolved, arrays


def _loss_config() -> dict:
    return {
        "kind": "cms_jpsi_doublemuon_loss",
        "num_slices": 4,
        "p": 1,
        "raw_swd": 0.0,
        "marginal_w1": 0.0,
        "mass_w1": 0.0,
        "resonance_mass_w1": 0.0,
        "physics_swd": 0.0,
        "mass_kin_swd": 0.0,
        "transverse_w1": 0.1,
        "longitudinal_w1": 0.0,
        "tail_w1": 0.0,
        "pair_mass_w1": 0.1,
        "pair_pt_w1": 0.1,
        "lepton_pt_w1": 0.1,
        "delta_phi_w1": 0.0,
        "delta_eta_w1": 0.0,
        "pair_rapidity_w1": 0.0,
        "physics_coord_swd": 0.0,
        "mmd": 0.0,
    }


def _factories(arrays: dict) -> dict:
    return {
        name: CmsJpsiDoubleMuonLossFactory(
            region["x_train"], region["z_train"], _loss_config(), [MUON_MASS, MUON_MASS]
        )
        for name, region in arrays.items()
    }


def _stage_noise(model) -> None:
    """The stage-1 noise policy of the Run H/J lineage: core 1.0, tail 0.25."""
    model.set_component_noise_multipliers(
        encoder_core=1.0, encoder_tail=0.0, decoder_core=1.0, decoder_tail=0.25
    )


def _rescale_muon_pt(values: np.ndarray, delta_log_pt: np.ndarray) -> np.ndarray:
    """Multiply each muon's pT by exp(delta) and put it back on the muon shell."""
    out = np.array(values, dtype=np.float32, copy=True)
    for muon in range(2):
        factor = np.exp(delta_log_pt[:, muon]).astype(np.float32)
        out[:, 4 * muon] *= factor
        out[:, 4 * muon + 1] *= factor
        px, py, pz = (
            out[:, 4 * muon],
            out[:, 4 * muon + 1],
            out[:, 4 * muon + 2],
        )
        out[:, 4 * muon + 3] = np.sqrt(
            px * px + py * py + pz * pz + MUON_MASS**2
        ).astype(np.float32)
    return out


class StructuredScaleParameterTests(unittest.TestCase):
    """(a) parameter count, init value, and the one-scalar property."""

    def test_single_global_scale_parameter_at_the_declared_calibration(self):
        model, config, _arrays_ = _build(STRUCT_CONFIG)
        encoder_mode, decoder_mode = declared_amplitude_modes(config)
        self.assertEqual(decoder_mode, "structured_scale")
        self.assertEqual(encoder_mode, "learned")  # the encoder is untouched
        parameters = structured_scale_parameters(model)
        self.assertEqual(list(parameters), ["decoder.amplitude_scale"])
        scale = model.decoder.amplitude_scale
        self.assertEqual(tuple(scale.shape), ())
        self.assertEqual(int(scale.numel()), 1)
        self.assertTrue(scale.requires_grad)
        self.assertAlmostEqual(float(scale.detach()), 1.10, places=6)
        # The decoder has no other trainable parameter: head and trunk are gone.
        decoder_trainable = sum(
            p.numel() for p in model.decoder.parameters() if p.requires_grad
        )
        self.assertEqual(decoder_trainable, 1)
        report = structured_scale_report(model)
        self.assertEqual(report["decoder"]["mode"], "global")
        self.assertEqual(report["decoder"]["num_parameters"], 1)
        self.assertEqual(report["decoder"]["min"], 0.5)
        self.assertEqual(report["decoder"]["max"], 2.0)

    def test_total_trainable_count_is_the_frozen_arm_plus_one(self):
        meanoff, _, _ = _build(MEANOFF_CONFIG)
        struct, _, _ = _build(STRUCT_CONFIG)
        self.assertEqual(
            trainable_parameter_count(struct),
            trainable_parameter_count(meanoff) + 1,
        )

    def test_per_eta_bin_mode_creates_one_parameter_per_kernel_bin(self):
        model_config = dict(_resolved(STRUCT_CONFIG)["model"])
        overrides = dict(model_config["decoder_noise_overrides"])
        overrides["amplitude_scale_mode"] = "per_eta_bin"
        overrides["amplitude_scale_init"] = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25]
        model_config["decoder_noise_overrides"] = overrides
        model, _, _ = _build(STRUCT_CONFIG, model_config=model_config)
        scale = model.decoder.amplitude_scale
        self.assertEqual(int(scale.numel()), 6)
        np.testing.assert_allclose(
            scale.detach().numpy(), [1.0, 1.05, 1.1, 1.15, 1.2, 1.25], rtol=1e-6
        )
        report = structured_scale_report(model)
        self.assertEqual(report["decoder"]["mode"], "per_eta_bin")
        self.assertEqual(report["decoder"]["num_parameters"], 6)
        idx = np.arange(8)
        z = torch.as_tensor(_pairs(8, 3.0969, 9))
        coordinates = p4_to_cylindrical(z)
        step = model.decoder.steps[0]
        floor = CylindricalFlowStep._sigma_floor(step, coordinates)
        scaled = step._sigma_floor(coordinates)
        edges = torch.as_tensor(step.sigma_floor_spec["eta_bins"])
        minus_bin = torch.clamp(
            torch.bucketize(coordinates[:, 1].abs(), edges, right=False) - 1,
            min=0,
            max=5,
        )
        plus_bin = torch.clamp(
            torch.bucketize(coordinates[:, 4].abs(), edges, right=False) - 1,
            min=0,
            max=5,
        )
        values = scale.detach()
        expected = torch.stack(
            [
                floor[:, 0] * values[minus_bin],
                floor[:, 1] * values[minus_bin],
                floor[:, 2] * values[minus_bin],
                floor[:, 3] * values[plus_bin],
                floor[:, 4] * values[plus_bin],
                floor[:, 5] * values[plus_bin],
            ],
            dim=1,
        )
        self.assertTrue(torch.allclose(scaled, expected, rtol=1e-6, atol=1e-9))

    def test_wrong_length_per_bin_init_is_rejected(self):
        model_config = dict(_resolved(STRUCT_CONFIG)["model"])
        overrides = dict(model_config["decoder_noise_overrides"])
        overrides["amplitude_scale_mode"] = "per_eta_bin"
        overrides["amplitude_scale_init"] = [1.0, 1.1]
        model_config["decoder_noise_overrides"] = overrides
        with self.assertRaises(ValueError):
            build_joint_autoencoder(model_config, _arrays(), MUON_MASS, None)

    def test_declared_calibration_equality_with_the_frozen_kneeamp_kernel(self):
        """structured_scale at init IS the frozen kneeAmp kernel, numerically.

        The kernel floor is the SHIPPED table set and scale = 1.10; kneeAmp's
        tables are the same tables pre-multiplied by 1.10. The two amplitude
        fields must agree to float32 round-off, which is what makes the only
        controlled change between the arms 'the number is trainable'.
        """
        struct, _, _ = _build(STRUCT_CONFIG)
        kneeamp, _, _ = _build(KNEEAMP_CONFIG)
        z = torch.as_tensor(_pairs(32, 3.0969, 11))
        coordinates = p4_to_cylindrical(z)
        struct_floor = struct.decoder.steps[0]._sigma_floor(coordinates)
        kneeamp_floor = kneeamp.decoder.steps[0]._sigma_floor(coordinates)
        # Only the log-pT coordinates carry the calibrated amplitude. The eta/phi
        # channels are zero-amplitude in both kernels and their 1e-6 numerical
        # floor is multiplied by `scale` here, which is physically irrelevant
        # (kneeAmp's +10 % was applied to the twelve log-pT kernel numbers only).
        logpt = [0, 3]
        self.assertTrue(
            torch.allclose(
                struct_floor[:, logpt],
                kneeamp_floor[:, logpt],
                rtol=2e-5,
                atol=1e-9,
            ),
            msg=(
                "structured_scale at init must reproduce the frozen kneeAmp "
                "kernel; max |delta| = "
                f"{float((struct_floor[:, logpt] - kneeamp_floor[:, logpt]).detach().abs().max())}"
            ),
        )
        # Both flow steps, not just the first.
        struct_floor_1 = struct.decoder.steps[1]._sigma_floor(coordinates)
        kneeamp_floor_1 = kneeamp.decoder.steps[1]._sigma_floor(coordinates)
        self.assertTrue(
            torch.allclose(
                struct_floor_1[:, logpt],
                kneeamp_floor_1[:, logpt],
                rtol=2e-5,
                atol=1e-9,
            )
        )

    def test_structured_amplitude_is_clamped_to_its_declared_band(self):
        model, _, _ = _build(STRUCT_CONFIG)
        z = torch.as_tensor(_pairs(8, 3.0969, 5))
        coordinates = p4_to_cylindrical(z)
        step = model.decoder.steps[0]
        base = CylindricalFlowStep._sigma_floor(step, coordinates)
        with torch.no_grad():
            step.amplitude_scale_parameter.fill_(5.0)
        self.assertTrue(
            torch.allclose(step._sigma_floor(coordinates), base * 2.0, rtol=1e-6)
        )
        with torch.no_grad():
            step.amplitude_scale_parameter.fill_(0.1)
        self.assertTrue(
            torch.allclose(step._sigma_floor(coordinates), base * 0.5, rtol=1e-6)
        )

    def test_misdeclared_structured_scale_configs_are_rejected(self):
        base = dict(_resolved(STRUCT_CONFIG)["model"])
        # No kernel: nothing supplies the shape.
        missing_spec = dict(base)
        overrides = dict(base["decoder_noise_overrides"])
        overrides.pop("core_sigma_floor_spec")
        missing_spec["decoder_noise_overrides"] = overrides
        with self.assertRaises(ValueError):
            build_joint_autoencoder(missing_spec, _arrays(), MUON_MASS, None)
        # Frozen flag absent: the head would add a second, per-event amplitude.
        unfrozen = dict(base)
        overrides = dict(base["decoder_noise_overrides"])
        overrides["freeze_noise_amplitude"] = False
        unfrozen["decoder_noise_overrides"] = overrides
        with self.assertRaises(ValueError):
            build_joint_autoencoder(unfrozen, _arrays(), MUON_MASS, None)

    def test_amplitude_keys_without_the_mode_are_rejected(self):
        base = dict(_resolved(MEANOFF_CONFIG)["model"])
        overrides = dict(base["decoder_noise_overrides"])
        overrides["amplitude_scale_init"] = 1.2
        base["decoder_noise_overrides"] = overrides
        with self.assertRaises(ValueError):
            build_joint_autoencoder(base, _arrays(), MUON_MASS, None)

    def test_unknown_amplitude_mode_is_rejected(self):
        base = dict(_resolved(MEANOFF_CONFIG)["model"])
        overrides = dict(base["decoder_noise_overrides"])
        overrides["noise_amplitude_mode"] = "structured_scal"  # typo
        base["decoder_noise_overrides"] = overrides
        with self.assertRaises(ValueError):
            build_joint_autoencoder(base, _arrays(), MUON_MASS, None)

    def test_inert_companion_knobs_are_rejected_loudly(self):
        struct = dict(_resolved(STRUCT_CONFIG)["model"])
        # amplitude_epsilon belongs to kernel_trainable and would be inert here.
        with_epsilon = dict(struct)
        with_epsilon["decoder_noise_overrides"] = {
            **struct["decoder_noise_overrides"],
            "amplitude_epsilon": 0.5,
        }
        with self.assertRaises(ValueError):
            build_joint_autoencoder(with_epsilon, _arrays(), MUON_MASS, None)
        # A non-unit kernel `scale` would be a second calibration multiplier.
        with_spec_scale = dict(struct)
        with_spec_scale["decoder_noise_overrides"] = {
            **struct["decoder_noise_overrides"],
            "core_sigma_floor_spec": {
                **struct["decoder_noise_overrides"]["core_sigma_floor_spec"],
                "scale": 1.1,
            },
        }
        with self.assertRaises(ValueError):
            build_joint_autoencoder(with_spec_scale, _arrays(), MUON_MASS, None)


class StructuredScaleGradientTests(unittest.TestCase):
    """(b) the one live parameter is reachable, and the guard still bites."""

    def test_scale_receives_gradient_and_no_trainable_tensor_is_dead(self):
        model, _, arrays = _build(STRUCT_CONFIG)
        _stage_noise(model)
        factories = _factories(arrays)
        x = torch.as_tensor(arrays["jpsi"]["x_train"])
        z = torch.as_tensor(arrays["jpsi"]["z_train"])
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )
        optimizer.zero_grad(set_to_none=True)
        latent = model.encode(x)
        decoded = model.decode(z)
        loss = factories["jpsi"].x_reco_loss(x, model.decode(latent)) + (
            factories["jpsi"].z_prior_loss(z, latent)
        ) + factories["jpsi"].x_sim_loss(x, decoded)
        loss.backward()
        report = assert_parameter_activity(model, context="structured-scale-test")
        self.assertEqual(report["dead_trainable_tensors"], [])
        scale = model.decoder.amplitude_scale
        self.assertIsNotNone(scale.grad)
        self.assertGreater(float(scale.grad.abs().sum()), 0.0)
        self.assertTrue(bool(torch.isfinite(scale.grad).all()))

    def test_activity_guard_fires_when_the_scale_is_structurally_dead(self):
        model, _, arrays = _build(STRUCT_CONFIG)
        _stage_noise(model)
        factories = _factories(arrays)
        x = torch.as_tensor(arrays["jpsi"]["x_train"])
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )
        optimizer.zero_grad(set_to_none=True)
        # Encoder-only loss: the scale takes no part, exactly the 2026-10-14
        # failure class the guard exists to catch.
        torch.mean(model.encode(x) ** 2).backward()
        with self.assertRaises(RuntimeError) as caught:
            assert_parameter_activity(model, context="dead-scale")
        self.assertIn("received no gradient", str(caught.exception))

    def test_structured_scale_contract_rejects_mode_parameter_mismatches(self):
        model, config, _ = _build(STRUCT_CONFIG)
        assert_structured_scale_contract(model, config, "ok")
        meanoff = _resolved(MEANOFF_CONFIG)
        with self.assertRaises(RuntimeError):
            assert_structured_scale_contract(model, meanoff, "declared-not-attached")
        stripped_model, struct_config, _ = _build(STRUCT_CONFIG)
        del stripped_model.decoder._parameters["amplitude_scale"]
        with self.assertRaises(RuntimeError):
            assert_structured_scale_contract(
                stripped_model, struct_config, "attached-not-declared"
            )

    def test_the_anchor_route_reaches_the_structured_scale(self):
        """Plan A2 route 2: the existing width anchor must see the new amplitude.

        WidthAnchor reads the decoder's injected sigma through
        noise_layout.read_sigma, which reads the step's (scaled) `_sigma_floor`,
        so the existing per-region anchor term gives the structured amplitude a
        gradient. This is what makes the anchor route config-reachable without a
        second amplitude implementation.
        """
        from width_anchor import WidthAnchor  # noqa: PLC0415 - route check

        model, _, arrays = _build(STRUCT_CONFIG)
        _stage_noise(model)
        z = torch.as_tensor(arrays["jpsi"]["z_train"])
        model.decode(z)  # cache last_coordinates/last_condition for the anchor
        anchor = WidthAnchor(weight=20.0)
        value, detail = anchor.loss(model, "jpsi")
        self.assertTrue(np.isfinite(float(value.detach())))
        self.assertIn("ratio", detail)
        value.backward()
        scale = model.decoder.amplitude_scale
        self.assertIsNotNone(scale.grad)
        self.assertGreater(float(scale.grad.abs().sum()), 0.0)


class StructuredScaleCheckpointTests(unittest.TestCase):
    """(e) the new parameter survives a save/load round-trip bit-for-bit."""

    def test_checkpoint_round_trip_restores_the_scale_exactly(self):
        model, _, _ = _build(STRUCT_CONFIG)
        with torch.no_grad():
            model.decoder.amplitude_scale.fill_(1.234567)
            model.encoder.steps[0].head.bias.add_(0.01)
        payload = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }
        restored, _, _ = _build(STRUCT_CONFIG)
        summary = _load_state(restored, payload)
        self.assertEqual(summary["dropped"], 0, msg=summary)
        self.assertAlmostEqual(
            float(restored.decoder.amplitude_scale.detach()), 1.234567, places=6
        )
        for key, value in model.state_dict().items():
            self.assertTrue(
                torch.equal(value, restored.state_dict()[key]), msg=key
            )

    def test_state_dict_has_no_scale_key_for_legacy_configs(self):
        for config_path in (MEANOFF_CONFIG, KNEEAMP_CONFIG, KNEEAMP_TRAIN_CONFIG):
            model, _, _ = _build(config_path)
            self.assertEqual(structured_scale_parameters(model), {}, msg=str(config_path))


def _write_flat_pairs(path: Path, truth: np.ndarray, reco: np.ndarray) -> None:
    with h5py.File(path, "w") as handle:
        handle.create_dataset("truth", data=truth)
        handle.create_dataset("reco", data=reco)


def _write_grouped_pairs(
    path: Path,
    blocks: dict[str, dict[str, np.ndarray]],
) -> None:
    with h5py.File(path, "w") as handle:
        for name, block in blocks.items():
            group = handle.create_group(name)
            for key, values in block.items():
                group.create_dataset(key, data=values)


def _paired_protocol(*, weight: float = 1.0, form: str = "lognormal_logpt",
                     batch: int = 16, region: str = "jpsi") -> dict:
    return {
        "enabled": True,
        "path": "unused-in-this-test.h5",
        "weight": weight,
        "n_events": None,
        "batch": batch,
        "space": "standardized",
        "form": form,
        "region": region,
    }


@unittest.skipIf(h5py is None, "h5py not available")
class PairedCalibrationConfigTests(unittest.TestCase):
    """(d, part 1) the config block is loud when it is wrong or inert."""

    def test_absent_block_is_off_and_free(self):
        self.assertEqual(build_paired_calibration({}, ["jpsi", "z"]), None)
        self.assertEqual(
            validate_paired_calibration_config({}), {"enabled": False}
        )

    def test_disabled_block_is_inert_but_reports_its_declared_knobs(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            normalized = validate_paired_calibration_config(
                {
                    "paired_calibration": {
                        "enabled": False,
                        "path": "does/not/matter.h5",
                        "weight": 2.0,
                    }
                },
                log=print,
            )
        self.assertEqual(normalized, {"enabled": False})
        text = captured.getvalue()
        self.assertIn("WARNING", text)
        self.assertIn("NO effect", text)
        self.assertEqual(
            build_paired_calibration(
                {"paired_calibration": {"enabled": False}}, ["jpsi"]
            ),
            None,
        )

    def test_unknown_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            validate_paired_calibration_config(
                {"paired_calibration": {"enabled": True, "path": "x.h5", "typo": 1}},
                allow_missing_path=True,
            )

    def test_misspelt_top_level_block_is_reported(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            validate_paired_calibration_config(
                {"paired_calibraton": {"enabled": True, "path": "x.h5"}},
                allow_missing_path=True,
            )
        text = captured.getvalue()
        self.assertIn("NOT read", text)
        self.assertIn("paired_calibraton", text)

    def test_malformed_values_are_rejected(self):
        for block in (
            {"enabled": True, "path": "x.h5", "form": "nll"},
            {"enabled": True, "path": "x.h5", "space": "raw"},
            {"enabled": True, "path": "x.h5", "weight": 0.0},
            {"enabled": True, "path": "x.h5", "batch": 1},
            {"enabled": True, "path": "x.h5", "n_events": 1},
            {"enabled": True, "path": "x.h5", "groups": "jpsi"},
        ):
            with self.assertRaises(ValueError, msg=str(block)):
                validate_paired_calibration_config(
                    {"paired_calibration": block}, allow_missing_path=True
                )

    def test_missing_path_is_a_hard_error_but_dry_run_may_skip_it(self):
        config = {"paired_calibration": _paired_protocol()}
        config["paired_calibration"]["path"] = "definitely/absent/file.h5"
        captured = io.StringIO()
        with redirect_stdout(captured):
            summary = validate_paired_calibration_config(
                config, allow_missing_path=True, log=print
            )
        self.assertEqual(summary["status"], "missing_allowed_in_dry_run")
        self.assertIn("DRY-RUN", captured.getvalue())
        with self.assertRaises(FileNotFoundError):
            validate_paired_calibration_config(config, allow_missing_path=False)
        with self.assertRaises(FileNotFoundError):
            build_paired_calibration(config, ["jpsi", "z"])


@unittest.skipIf(h5py is None, "h5py not available")
class PairedCalibrationLayoutTests(unittest.TestCase):
    """(d, part 2) layout support, filtering, and the Upsilon holdout."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_flat_root_layout_is_tiled_and_flattened(self):
        truth = _pairs(12, 3.0969, 1).reshape(12, 2, 4)
        reco = _pairs(12, 3.0969, 2).reshape(12, 2, 4)
        path = self.tmp / "flat.h5"
        _write_flat_pairs(path, truth, reco)
        pools = load_paired_calibration_pairs(
            path, ["jpsi", "z"], region="jpsi", split=None
        )
        self.assertEqual(list(pools), ["jpsi"])
        truth_flat, reco_flat = pools["jpsi"]
        self.assertEqual(truth_flat.shape, (12, 8))
        np.testing.assert_array_equal(truth_flat, truth.reshape(12, 8))
        np.testing.assert_array_equal(reco_flat, reco.reshape(12, 8))

    def test_sample_group_layout_is_supported(self):
        truth = _pairs(10, 91.1876, 3).reshape(10, 2, 4)
        reco = _pairs(10, 91.1876, 4).reshape(10, 2, 4)
        path = self.tmp / "sample.h5"
        with h5py.File(path, "w") as handle:
            group = handle.create_group("sample")
            group.create_dataset("truth", data=truth)
            group.create_dataset("reco", data=reco)
        pools = load_paired_calibration_pairs(path, ["z"], region="z")
        self.assertEqual(pools["z"][0].shape, (10, 8))

    def test_flat_pool_with_two_regions_requires_an_explicit_region(self):
        truth = _pairs(8, 3.0969, 1)
        reco = _pairs(8, 3.0969, 2)
        path = self.tmp / "flat.h5"
        _write_flat_pairs(path, truth, reco)
        with self.assertRaises(ValueError):
            load_paired_calibration_pairs(path, ["jpsi", "z"], split=None)

    def test_group_layout_applies_match_and_split_filters(self):
        n = 10
        truth = _pairs(n, 3.0969, 1).reshape(n, 2, 4)
        reco = _pairs(n, 3.0969, 2).reshape(n, 2, 4)
        match_status = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0], dtype=np.int32)
        split = np.array([0, 2, 0, 1, 0, 0, 0, 0, 2, 0], dtype=np.int32)
        path = self.tmp / "grouped.h5"
        _write_grouped_pairs(
            path,
            {
                "jpsi": {
                    "truth": truth,
                    "reco": reco,
                    "match_status": match_status,
                    "split": split,
                },
                "z": {
                    "truth": _pairs(n, 91.1876, 3).reshape(n, 2, 4),
                    "reco": _pairs(n, 91.1876, 4).reshape(n, 2, 4),
                    "match_status": np.zeros(n, dtype=np.int32),
                    "split": np.zeros(n, dtype=np.int32),
                },
            },
        )
        pools = load_paired_calibration_pairs(
            path, ["jpsi", "z"], groups=["jpsi", "z"], split=0, matched_only=True
        )
        # survivors: status == 0 and split == 0 -> indices 0, 4, 5, 7, 9
        self.assertEqual(pools["jpsi"][0].shape[0], 5)
        np.testing.assert_array_equal(
            pools["jpsi"][0],
            truth[[0, 4, 5, 7, 9]].reshape(5, 8),
        )
        self.assertEqual(pools["z"][0].shape[0], 10)

    def test_upsilon_and_control_groups_are_not_consumed(self):
        n = 6
        blocks = {}
        for name, mass in (
            ("jpsi", 3.0969),
            ("z", 91.1876),
            ("upsilon1s", 9.4603),
            ("misspec_jpsi", 3.0969),
        ):
            blocks[name] = {
                "truth": _pairs(n, mass, 1).reshape(n, 2, 4),
                "reco": _pairs(n, mass, 2).reshape(n, 2, 4),
                "match_status": np.zeros(n, dtype=np.int32),
                "split": np.zeros(n, dtype=np.int32),
            }
        path = self.tmp / "with_upsilon.h5"
        _write_grouped_pairs(path, blocks)
        captured = io.StringIO()
        with redirect_stdout(captured):
            pools = load_paired_calibration_pairs(
                path, ["jpsi", "z"], log=print, split=0
            )
        self.assertEqual(sorted(pools), ["jpsi", "z"])
        text = captured.getvalue()
        self.assertIn("upsilon1s", text)
        self.assertIn("misspec_jpsi", text)
        self.assertIn("not consuming", text)
        # A config that names the held-out group is a hard error, not a warning.
        with self.assertRaises(ValueError):
            load_paired_calibration_pairs(
                path, ["jpsi", "z"], groups=["jpsi", "upsilon1s"], split=0
            )

    def test_corrupt_files_are_hard_errors(self):
        path = self.tmp / "no_pairs.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("something", data=np.zeros(4))
        with self.assertRaises(RuntimeError):
            load_paired_calibration_pairs(path, ["jpsi"], region="jpsi")
        bad_shape = self.tmp / "bad_shape.h5"
        _write_flat_pairs(bad_shape, np.zeros((8, 3), np.float32), np.zeros((8, 3), np.float32))
        with self.assertRaises(ValueError):
            load_paired_calibration_pairs(bad_shape, ["jpsi"], region="jpsi")
        non_finite = self.tmp / "nan.h5"
        truth = _pairs(8, 3.0969, 1)
        reco = _pairs(8, 3.0969, 2)
        reco[2, 0] = np.nan
        _write_flat_pairs(non_finite, truth, reco)
        with self.assertRaises(ValueError):
            load_paired_calibration_pairs(non_finite, ["jpsi"], region="jpsi")
        mismatched = self.tmp / "mismatch.h5"
        _write_flat_pairs(mismatched, _pairs(8, 3.0969, 1), _pairs(9, 3.0969, 2))
        with self.assertRaises(ValueError):
            load_paired_calibration_pairs(mismatched, ["jpsi"], region="jpsi")

    def test_n_events_cap_is_applied_deterministically(self):
        truth = _pairs(100, 3.0969, 1)
        reco = _pairs(100, 3.0969, 2)
        path = self.tmp / "flat.h5"
        _write_flat_pairs(path, truth, reco)
        config = {
            "paired_calibration": {
                **_paired_protocol(),
                "path": str(path),
                "n_events": 40,
                "batch": 8,
            },
            "region_order": ["jpsi"],
        }
        calibration = build_paired_calibration(config, ["jpsi"], seed=7)
        self.assertEqual(calibration.events, 40)
        again = build_paired_calibration(config, ["jpsi"], seed=7)
        np.testing.assert_array_equal(calibration.truth, again.truth)


class PairedCalibrationLossTests(unittest.TestCase):
    """(d, part 3) the term itself: direction, history keys, and the MSE caveat."""

    def test_lognormal_nll_matches_the_declared_formula(self):
        delta = torch.zeros(4, 2)
        sigma = torch.full((4, 2), 0.1)
        expected = float(torch.log(torch.tensor(0.1))) + 0.5 * float(
            torch.log(torch.tensor(1.0))
        )
        # (delta + sigma^2/2)^2 / (2 sigma^2) + log sigma
        expected = float(np.log(0.1)) + (0.5 * 0.1 * 0.1) ** 2 / (2 * 0.1 * 0.1)
        self.assertAlmostEqual(float(lognormal_logpt_nll(delta, sigma)), expected, places=6)
        with self.assertRaises(ValueError):
            lognormal_logpt_nll(torch.zeros(4, 2), torch.zeros(4, 3))

    def test_lognormal_nll_is_minimised_near_the_declared_sigma(self):
        rng = np.random.default_rng(0)
        sigma_true = 0.1
        eps = rng.standard_normal(20000)
        delta = torch.as_tensor(
            (-0.5 * sigma_true**2 + sigma_true * eps).reshape(-1, 1)
        )
        values = {
            factor: float(
                lognormal_logpt_nll(
                    delta, torch.full_like(delta, factor * sigma_true)
                )
            )
            for factor in (0.5, 0.8, 1.0, 1.25, 2.0)
        }
        self.assertLess(values[1.0], values[0.5])
        self.assertLess(values[1.0], values[2.0])
        self.assertLess(values[0.8], values[2.0])

    def test_lognormal_loss_identifies_the_amplitude_and_moves_it_up(self):
        """Synthetic pairs generated at scale 1.1: the NLL must pull 0.7 -> ~1.1."""
        model, _, arrays = _build(STRUCT_CONFIG)
        _stage_noise(model)
        z = torch.as_tensor(arrays["jpsi"]["z_train"])
        _deterministic_decode(model, z)
        sigma = injected_per_muon_sigma(model)  # at the initialised scale 1.1
        rng = np.random.default_rng(3)
        eps = torch.as_tensor(rng.standard_normal(tuple(sigma.shape)), dtype=torch.float32)
        # Declared bench convention: delta ~ Normal(-sigma^2/2, sigma^2).
        delta = -0.5 * sigma.detach() ** 2 + sigma.detach() * eps
        reco = _rescale_muon_pt(arrays["jpsi"]["z_train"], delta.numpy())
        calibration = PairedCalibration(
            {"jpsi": (arrays["jpsi"]["z_train"], reco)},
            batch=len(reco),
            weight=1.0,
            form="lognormal_logpt",
            space="standardized",
            region_order=["jpsi"],
        )
        _stage_noise(model)
        with torch.no_grad():
            model.decoder.amplitude_scale.fill_(0.7)
        optimizer = torch.optim.Adam([model.decoder.amplitude_scale], lr=0.02)
        sampling_rng = np.random.default_rng(11)
        first = None
        for _ in range(60):
            optimizer.zero_grad(set_to_none=True)
            value, _detail = calibration.loss(
                model, {}, sampling_rng, torch.device("cpu")
            )
            if first is None:
                first = float(value.detach())
            value.backward()
            optimizer.step()
        final = float(model.decoder.amplitude_scale.detach())
        self.assertGreater(final, 0.95)
        self.assertLess(final, 1.3)
        self.assertLess(float(value.detach()), first)

    def test_mse_form_is_a_valid_loss_on_synthetic_pairs(self):
        model, _, arrays = _build(STRUCT_CONFIG)
        _stage_noise(model)
        calibration = PairedCalibration(
            {"jpsi": (arrays["jpsi"]["z_train"], arrays["jpsi"]["x_train"])},
            batch=16,
            weight=1.0,
            form="mse",
            space="standardized",
            region_order=["jpsi"],
        )
        factories = _factories(arrays)
        value, detail = calibration.loss(
            model, factories, np.random.default_rng(0), torch.device("cpu")
        )
        self.assertTrue(bool(torch.isfinite(value)))
        self.assertEqual(detail["pairs"], 16)
        self.assertIn("jpsi", detail["regions"])


def _epoch_config(form: str, path: str | None = None) -> dict:
    return {
        "region_order": ["jpsi"],
        "region_weights": {"jpsi": 1.0},
        "loaders": {
            "train_batch_size": 16,
            "steps_per_epoch": 1,
            "sampling": "random",
            "epoch_definition": "fixed_steps",
            "min_events_per_update": 0,
        },
        "scoring_rule": {},
        "discriminator": {},
        "paired_calibration": (
            None
            if path is None
            else {
                "enabled": True,
                "path": path,
                "weight": 0.5,
                "n_events": None,
                "batch": 8,
                "space": "standardized",
                "form": form,
                "region": "jpsi",
            }
        ),
    }


def _epoch_stage() -> dict:
    return {
        "name": "test_stage",
        "epochs": 1,
        "lr": 1e-3,
        "optimizer": "adamw",
        "beta": 1.0,
        "lamb": 1.0,
        "tau": 1.0,
        "nu_e": 0.0,
        "nu_d": 0.0,
        "zeta": 0.0,
        "kappa": 0.0,
        "num_slices": 4,
        "weight_decay": 0.0,
        "core_noise_multiplier": 1.0,
        "tail_noise_multiplier": 0.25,
        "gradient_clip_norm": 1.0,
    }


class PairedCalibrationEpochTests(unittest.TestCase):
    """(d, part 4) one optimizer step records the term and changes the update."""

    def _run_epoch(self, calibration, *, seed: int = 1729):
        model, _, arrays = _build(STRUCT_CONFIG)
        model.set_component_noise_multipliers(
            encoder_core=1.0, encoder_tail=0.0, decoder_core=1.0, decoder_tail=0.25
        )
        factories = _factories(arrays)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )
        result = train_joint_epoch(
            model,
            optimizer,
            {"jpsi": arrays["jpsi"]},
            {"jpsi": factories["jpsi"]},
            _epoch_config("mse"),
            _epoch_stage(),
            device=torch.device("cpu"),
            seed=seed,
            epoch_index=1,
            paired_calibration=calibration,
        )
        return model, result

    def test_disabled_term_adds_no_history_keys(self):
        model, result = self._run_epoch(None)
        for key in result:
            self.assertNotIn("paired_calibration", key)
        self.assertIn("structured_scale", result)

    def test_enabled_term_records_loss_weight_and_pair_count(self):
        _, _, arrays = _build(STRUCT_CONFIG)
        calibration = PairedCalibration(
            {"jpsi": (arrays["jpsi"]["z_train"], arrays["jpsi"]["x_train"])},
            batch=8,
            weight=0.5,
            form="mse",
            space="standardized",
            region_order=["jpsi"],
        )
        model, result = self._run_epoch(calibration)
        for key in (
            "paired_calibration_loss",
            "paired_calibration_weighted",
            "paired_calibration_pairs",
        ):
            self.assertIn(key, result)
            self.assertTrue(np.isfinite(result[key]))
        self.assertEqual(result["paired_calibration_pairs"], 8.0)
        self.assertAlmostEqual(
            result["paired_calibration_weighted"],
            0.5 * result["paired_calibration_loss"],
            places=6,
        )

    def test_lognormal_term_epoch_records_sigma_and_moves_the_scale(self):
        model, _, arrays = _build(STRUCT_CONFIG)
        _stage_noise(model)
        z = torch.as_tensor(arrays["jpsi"]["z_train"])
        _deterministic_decode(model, z)
        sigma = injected_per_muon_sigma(model)
        rng = np.random.default_rng(5)
        eps = torch.as_tensor(rng.standard_normal(tuple(sigma.shape)), dtype=torch.float32)
        delta = -0.5 * sigma.detach() ** 2 + sigma.detach() * eps
        reco = _rescale_muon_pt(arrays["jpsi"]["z_train"], delta.numpy())
        calibration = PairedCalibration(
            {"jpsi": (arrays["jpsi"]["z_train"], reco)},
            batch=8,
            weight=1.0,
            form="lognormal_logpt",
            space="standardized",
            region_order=["jpsi"],
        )
        model, result = self._run_epoch(calibration)
        for key in (
            "paired_calibration_loss",
            "paired_calibration_weighted",
            "paired_calibration_pairs",
            "paired_calibration_sigma_mean",
            "paired_calibration_delta_std",
        ):
            self.assertIn(key, result)
        report = result["structured_scale"]["decoder"]
        self.assertNotAlmostEqual(report["values"][0], 1.10, places=6)


class LegacyPathUnchangedTests(unittest.TestCase):
    """(c) the freeze and kernel_trainable paths are bit-identical to pre-change."""

    def test_frozen_kernel_decode_is_bit_identical_to_the_reference(self):
        resolved = _resolved(MEANOFF_CONFIG)
        torch.manual_seed(7)
        model = build_joint_autoencoder(
            resolved["model"], _golden_arrays(), MUON_MASS, None
        )
        apply_declared_strips(model, resolved)
        self.assertTrue(mean_map_is_frozen(model))
        torch.manual_seed(1234)
        set_noise_multipliers(
            model,
            {
                "encoder_core": 0.0,
                "encoder_tail": 0.0,
                "decoder_core": 1.0,
                "decoder_tail": 0.25,
            },
        )
        decoded = (
            model.decode(torch.as_tensor(_fixed_pairs(16))).detach().numpy()
        )
        digest = hashlib.sha256(np.ascontiguousarray(decoded).tobytes()).hexdigest()
        self.assertEqual(digest, _MEANOFF_GOLDEN_DECODE_SHA256)

    def test_frozen_kneeamp_decode_matches_the_reference(self):
        resolved = _resolved(KNEEAMP_CONFIG)
        torch.manual_seed(7)
        model = build_joint_autoencoder(
            resolved["model"], _golden_arrays(), MUON_MASS, None
        )
        apply_declared_strips(model, resolved)
        torch.manual_seed(1234)
        set_noise_multipliers(
            model,
            {
                "encoder_core": 0.0,
                "encoder_tail": 0.0,
                "decoder_core": 1.0,
                "decoder_tail": 0.25,
            },
        )
        decoded = model.decode(torch.as_tensor(_fixed_pairs(16))).detach().numpy()
        summary = (
            float(decoded.mean()),
            float(decoded.std()),
            float(np.abs(decoded).max()),
            float(np.linalg.norm(decoded[:, :2], axis=1).mean()),
        )
        np.testing.assert_allclose(
            summary, _KNEEAMP_GOLDEN_SUMMARY, rtol=1e-6, atol=1e-9
        )

    def test_kernel_trainable_decode_matches_the_reference(self):
        resolved = _resolved(KNEEAMP_TRAIN_CONFIG)
        # kneeAmpTrain declares the mode at the model level, so both maps resolve
        # to kernel_trainable (only the decoder has a kernel to modulate). The
        # encoder is out of scope for this test; the decoder summary is the pin.
        self.assertEqual(
            declared_amplitude_modes(resolved),
            ("kernel_trainable", "kernel_trainable"),
        )
        torch.manual_seed(7)
        model = build_joint_autoencoder(
            resolved["model"], _golden_arrays(), MUON_MASS, None
        )
        apply_declared_strips(model, resolved)
        torch.manual_seed(1234)
        set_noise_multipliers(
            model,
            {
                "encoder_core": 1.0,
                "encoder_tail": 0.0,
                "decoder_core": 1.0,
                "decoder_tail": 0.25,
            },
        )
        decoded = model.decode(torch.as_tensor(_fixed_pairs(16))).detach().numpy()
        factor = model.decoder.steps[0].last_amplitude_factor
        summary = (
            float(decoded.mean()),
            float(decoded.std()),
            float(np.abs(decoded).max()),
            float(factor.mean()),
            float(factor.std()),
        )
        np.testing.assert_allclose(
            summary, _KNEEAMP_TRAIN_GOLDEN_SUMMARY, rtol=1e-6, atol=1e-9
        )

    def test_freeze_twice_is_idempotent(self):
        """run_joint applies the freeze before and after its checkpoint restores."""
        model, _, _ = _build(MEANOFF_CONFIG)
        inactive_before = len(
            [name for name, _ in model.named_parameters() if name.startswith("decoder.")]
        )
        # The model is already frozen by _build; a second pass must not raise and
        # must not change the parameter set.
        model.mean_mode_all_components = False
        self.assertEqual(freeze_mean_head(model), 0)
        self.assertEqual(
            len([name for name, _ in model.named_parameters() if name.startswith("decoder.")]),
            inactive_before,
        )


class WidthAnchorRouteTests(unittest.TestCase):
    """The 'structure + 1 calibrated parameter + declared width anchor' route."""

    def test_preflight_reports_the_derived_targets(self):
        config = _resolved(ANCHOR_CONFIG)
        captured = io.StringIO()
        with redirect_stdout(captured):
            summary = width_anchor_preflight(config)
        self.assertTrue(summary["enabled"])
        self.assertEqual(
            summary["stages"], ["runH_stage1_deterministic_warmup"]
        )
        self.assertEqual(
            summary["weights"], {"runH_stage1_deterministic_warmup": 20.0}
        )
        np.testing.assert_allclose(
            [summary["targets"]["jpsi"], summary["targets"]["z"]],
            [_ANCHOR_TARGETS["jpsi"], _ANCHOR_TARGETS["z"]],
            rtol=1e-12,
        )
        text = captured.getvalue()
        self.assertIn("[width-anchor] armed", text)
        self.assertIn("A=1.434", text)
        self.assertIn("jpsi=0.0110251", text)
        self.assertIn("z=0.0453533", text)

    def test_a_disabled_or_zero_weight_stage_is_reported_as_inert(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            summary = width_anchor_preflight(
                {
                    "region_order": ["jpsi"],
                    "stages": [
                        {
                            "name": "off_stage",
                            "enabled": False,
                            "width_anchor_weight": 20.0,
                        }
                    ],
                }
            )
        self.assertFalse(summary["enabled"])
        self.assertEqual(summary["inert"], [("off_stage", 20.0)])
        self.assertIn("WARNING", captured.getvalue())
        self.assertIn("NO effect", captured.getvalue())

    def test_a_training_region_without_a_measured_target_is_a_hard_error(self):
        config = dict(_resolved(ANCHOR_CONFIG))
        config["region_order"] = ["jpsi", "not_a_measured_region"]
        with self.assertRaises(RuntimeError):
            width_anchor_preflight(config)


class NewConfigTests(unittest.TestCase):
    """The two new configs are one controlled change each, and resolve by --run."""

    def test_structscale_is_one_controlled_change_versus_meanoff(self):
        baseline = _resolved(MEANOFF_CONFIG)
        candidate = _resolved(STRUCT_CONFIG)
        self.assertEqual(candidate["run_name"], "Run_J_structscale")
        enabled = [stage for stage in candidate["stages"] if stage.get("enabled", True)]
        self.assertEqual(len(enabled), 1)
        self.assertEqual(int(enabled[0]["epochs"]), 20)
        # Kernel shape and freeze flag inherited unchanged.
        self.assertEqual(
            baseline["model"]["decoder_noise_overrides"]["core_sigma_floor_spec"],
            candidate["model"]["decoder_noise_overrides"]["core_sigma_floor_spec"],
        )
        self.assertTrue(
            bool(
                candidate["model"]["decoder_noise_overrides"][
                    "freeze_noise_amplitude"
                ]
            )
        )
        self.assertTrue(bool(candidate["model"]["disable_mean_map"]))
        added = {
            key
            for key in candidate["model"]["decoder_noise_overrides"]
            if baseline["model"]["decoder_noise_overrides"].get(key)
            != candidate["model"]["decoder_noise_overrides"].get(key)
        }
        self.assertEqual(
            added,
            {
                "noise_amplitude_mode",
                "amplitude_scale_init",
                "amplitude_scale_min",
                "amplitude_scale_max",
                "amplitude_scale_mode",
            },
        )
        self.assertEqual(
            candidate["model"]["decoder_noise_overrides"]["noise_amplitude_mode"],
            "structured_scale",
        )
        self.assertEqual(
            float(
                candidate["model"]["decoder_noise_overrides"]["amplitude_scale_init"]
            ),
            1.10,
        )
        # Loss, stages and regions are inherited unchanged.
        self.assertEqual(baseline["loss"], candidate["loss"])
        self.assertEqual(baseline["region_order"], candidate["region_order"])
        self.assertEqual(
            [(stage["name"], stage.get("epochs")) for stage in baseline["stages"]],
            [(stage["name"], stage.get("epochs")) for stage in candidate["stages"]],
        )

    def test_paired_is_one_controlled_change_versus_structscale(self):
        baseline = _resolved(STRUCT_CONFIG)
        candidate = _resolved(PAIRED_CONFIG)
        self.assertEqual(candidate["run_name"], "Run_J_structscale_paired")
        self.assertEqual(baseline["model"], candidate["model"])
        self.assertEqual(baseline["loss"], candidate["loss"])
        self.assertEqual(baseline["stages"], candidate["stages"])
        block = candidate["paired_calibration"]
        self.assertTrue(block["enabled"])
        self.assertEqual(block["form"], "lognormal_logpt")
        self.assertEqual(block["weight"], 1.0)
        self.assertEqual(block["n_events"], 2000)
        self.assertEqual(block["batch"], 256)
        self.assertEqual(block["space"], "standardized")
        self.assertEqual(block["groups"], ["jpsi", "z"])
        self.assertEqual(
            block["path"], "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/calibration/delphes_pairs_calib.h5"
        )

    def test_anchor_is_one_controlled_change_versus_structscale(self):
        baseline = _resolved(STRUCT_CONFIG)
        candidate = _resolved(ANCHOR_CONFIG)
        self.assertEqual(candidate["run_name"], "Run_J_structscale_anchor")
        # Model, loss, regions and the whole stage schedule are inherited.
        self.assertEqual(baseline["model"], candidate["model"])
        self.assertEqual(baseline["loss"], candidate["loss"])
        self.assertEqual(baseline["region_order"], candidate["region_order"])
        self.assertNotIn("paired_calibration", candidate)
        for base_stage, anchor_stage in zip(
            baseline["stages"], candidate["stages"]
        ):
            self.assertEqual(base_stage["name"], anchor_stage["name"])
            self.assertEqual(base_stage.get("epochs"), anchor_stage.get("epochs"))
            self.assertEqual(
                base_stage.get("enabled", True), anchor_stage.get("enabled", True)
            )
            if anchor_stage["name"] == "runH_stage1_deterministic_warmup":
                # The one controlled change.
                self.assertEqual(float(anchor_stage["width_anchor_weight"]), 20.0)
            else:
                self.assertEqual(base_stage, anchor_stage)
        self.assertNotIn("width_anchor_weight", baseline["stages"][0])

    def test_run_aliases_resolve_the_new_configs(self):
        runs = available_runs()
        self.assertEqual(runs["J_structscale"], STRUCT_CONFIG)
        self.assertEqual(runs["J_structscale_paired"], PAIRED_CONFIG)
        self.assertEqual(runs["J_structscale_anchor"], ANCHOR_CONFIG)
        self.assertEqual(resolve_run("J_structscale").resolve(), STRUCT_CONFIG.resolve())
        self.assertEqual(
            resolve_run("J_structscale_anchor").resolve(), ANCHOR_CONFIG.resolve()
        )
        # Legacy resolution is unchanged.
        self.assertEqual(
            resolve_run("H_kneeStdMEANOFF").resolve(), MEANOFF_CONFIG.resolve()
        )

    def test_paired_config_dry_run_tolerates_its_real_file(self):
        """The real declaration validates against the real file when present."""
        config = _resolved(PAIRED_CONFIG)
        path = REPO_ROOT / config["paired_calibration"]["path"]
        if not path.exists():  # pragma: no cover - file is produced by the Lead
            self.skipTest("calibration file not present in this checkout")
        summary = validate_paired_calibration_config(
            config, allow_missing_path=False, region_order=config["region_order"]
        )
        self.assertEqual(summary["status"], "validated")
        self.assertEqual(sorted(summary["regions"]), ["jpsi", "z"])
        self.assertGreaterEqual(summary["total_pairs"], 1000)


if __name__ == "__main__":
    unittest.main()
