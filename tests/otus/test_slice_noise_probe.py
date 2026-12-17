"""Unit tests for the B1 finite-slice-noise probe (pure helpers only).

The probe itself needs a checkpoint and the cached locked splits; these tests
cover the parts that carry the arithmetic and the parameter bookkeeping.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota")):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from slice_noise_probe import (  # noqa: E402
    adam_single_step_direction,
    apply_perturbation,
    build_findings,
    clip_flat,
    collect_gradient,
    decode_zero_noise,
    distributional_subtotal,
    flatten_direction,
    gradient_stats,
    mean_map_median_abs_logpt,
    mean_map_rms_logpt,
    muon_pt,
    outlier_fraction,
    pair_mass,
    parse_int_list,
    restore_state,
    robust_half_width,
    sgd_direction,
    sign_flip_fraction,
    summarise,
)


class _Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Parameter(torch.zeros(3, dtype=torch.float32))
        self.frozen = torch.nn.Parameter(torch.ones(2, dtype=torch.float32), requires_grad=False)
        self.b = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))


class ParseIntListTests(unittest.TestCase):
    def test_parses_and_strips(self):
        self.assertEqual(parse_int_list(" 8, 32 ,1024 "), [8, 32, 1024])

    def test_rejects_zero_and_empty(self):
        with self.assertRaises(ValueError):
            parse_int_list("8,0")
        with self.assertRaises(ValueError):
            parse_int_list(" , ")


class GeometryTests(unittest.TestCase):
    def test_pair_mass_of_back_to_back_muons(self):
        row = np.array([[1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0]])
        self.assertAlmostEqual(float(pair_mass(row)[0]), 2.0, places=12)

    def test_pair_mass_rejects_wrong_shape(self):
        with self.assertRaises(ValueError):
            pair_mass(np.zeros((3, 7)))

    def test_muon_pt_is_per_muon(self):
        row = np.array([[3.0, 4.0, 0.0, 0.0, 6.0, 8.0, 0.0, 0.0]])
        np.testing.assert_allclose(muon_pt(row), [[5.0, 10.0]])

    def test_mean_map_rms_logpt_matches_a_known_scale(self):
        truth = np.array([[3.0, 4.0, 0.0, 0.0, 6.0, 8.0, 0.0, 0.0]])
        self.assertAlmostEqual(mean_map_rms_logpt(truth, truth), 0.0, places=12)
        scaled = truth.copy()
        scaled[:, [0, 1, 4, 5]] *= np.exp(0.05)
        self.assertAlmostEqual(mean_map_rms_logpt(scaled, truth), 0.05, places=10)
        self.assertAlmostEqual(mean_map_median_abs_logpt(scaled, truth), 0.05, places=10)


class RobustStatisticTests(unittest.TestCase):
    def test_robust_half_width_ignores_a_small_tail(self):
        core = np.full(1000, 3.1)
        core[:20] = 3.1 + 0.02
        core[-20:] = 3.1 - 0.02
        self.assertLess(robust_half_width(core), 0.06)

    def test_plain_std_is_inflated_by_outliers_while_the_robust_width_is_not(self):
        core = np.zeros(1000)
        core[:5] = 1.0
        self.assertGreater(np.std(core), 0.05)
        self.assertLess(robust_half_width(core), 0.01)

    def test_outlier_fraction_counts_the_tail(self):
        rng = np.random.default_rng(0)
        values = rng.normal(0.0, 1.0, 1000)
        values[:10] = 100.0
        self.assertAlmostEqual(outlier_fraction(values, 5.0), 0.01, delta=0.005)

    def test_outlier_fraction_is_zero_when_the_robust_width_vanishes(self):
        # More than half the sample identical => MAD = 0 and the 5-MAD criterion
        # is undefined; the function reports no measurable tail.
        self.assertEqual(outlier_fraction(np.zeros(1000), 5.0), 0.0)


class GradientStatisticTests(unittest.TestCase):
    def test_needs_two_replicates(self):
        with self.assertRaises(ValueError):
            gradient_stats([torch.zeros(4)])

    def test_orthogonal_replicates(self):
        first = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        second = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        stats = gradient_stats([first, second])
        self.assertAlmostEqual(stats["mean_gradient_norm"], float(torch.tensor([0.5, 0.5]).norm()), places=5)
        self.assertAlmostEqual(stats["pairwise_cosine_median"], 0.0, places=10)
        self.assertAlmostEqual(stats["relative_deviation_median"], 1.0, places=6)
        self.assertAlmostEqual(stats["noise_alignment_median"], 0.0, places=10)

    def test_identical_replicates_have_no_spread(self):
        gradient = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32)
        stats = gradient_stats([gradient.clone(), gradient.clone()])
        self.assertAlmostEqual(stats["relative_deviation_median"], 0.0, places=10)
        self.assertAlmostEqual(stats["pairwise_cosine_median"], 1.0, places=10)

    def test_flat_norm_and_median_index(self):
        base = torch.tensor([1.0, 0.0], dtype=torch.float32)
        far = torch.tensor([1.0, 1.0], dtype=torch.float32)
        stats = gradient_stats([base, base.clone(), far])
        self.assertEqual(stats["median_replicate_index"], 0)
        self.assertGreater(stats["deviation_norm_max"], stats["deviation_norm_min"])


class PerturbationTests(unittest.TestCase):
    def test_sgd_direction_scales_with_lr_and_updates(self):
        flat = torch.tensor([3.0, 4.0], dtype=torch.float32)
        update = sgd_direction(flat, 2e-4, 1)
        self.assertAlmostEqual(float(update.norm()), 2e-4 * 5.0, places=6)
        accumulated = sgd_direction(flat, 2e-4, 100)
        self.assertAlmostEqual(float(accumulated.norm()), 2e-4 * 5.0 * 10.0, places=6)

    def test_sgd_direction_rejects_bad_updates(self):
        with self.assertRaises(ValueError):
            sgd_direction(torch.ones(2), 1e-4, 0)

    def test_adam_single_step_is_unit_sized_per_coordinate(self):
        flat = torch.tensor([0.5, -2.0, 10.0], dtype=torch.float32)
        update = adam_single_step_direction(flat, 1e-3)
        for value in update:
            self.assertAlmostEqual(abs(float(value)), 1e-3, places=9)

    def test_apply_and_restore_touch_only_trainable_parameters(self):
        model = _Tiny()
        flat = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        with torch.no_grad():
            model.a.zero_()
            model.b.zero_()
        state = apply_perturbation(model, flat, scale=1.0)
        torch.testing.assert_close(model.a, torch.tensor([1.0, 2.0, 3.0]))
        torch.testing.assert_close(model.b, torch.tensor([4.0]))
        torch.testing.assert_close(model.frozen, torch.ones(2))
        restore_state(model, state)
        torch.testing.assert_close(model.a, torch.zeros(3))
        torch.testing.assert_close(model.b, torch.zeros(1))

    def test_collect_gradient_skips_frozen_and_zero_fills_missing(self):
        model = _Tiny()
        model.a.grad = torch.tensor([1.0, 1.0, 1.0])
        grads = collect_gradient(model)
        self.assertEqual(len(grads), 2)
        torch.testing.assert_close(grads[0], torch.ones(3))
        torch.testing.assert_close(grads[1], torch.zeros(1))

    def test_flatten_direction_concatenates_in_order(self):
        flat = flatten_direction([torch.tensor([1.0, 2.0]), torch.tensor([[3.0]])])
        torch.testing.assert_close(flat, torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64))


class ClippingTests(unittest.TestCase):
    def test_clip_scales_a_large_gradient_to_the_threshold(self):
        flat = torch.tensor([3.0, 4.0], dtype=torch.float32)
        clipped = clip_flat(flat, 1.0)
        self.assertAlmostEqual(float(clipped.norm()), 1.0, places=6)
        self.assertAlmostEqual(float(clipped[0] / clipped[1]), 0.75, places=6)

    def test_clip_leaves_a_small_gradient_alone(self):
        flat = torch.tensor([0.3, 0.4], dtype=torch.float32)
        torch.testing.assert_close(clip_flat(flat, 1.0), flat)

    def test_clip_with_non_positive_threshold_is_a_copy(self):
        flat = torch.tensor([3.0, 4.0], dtype=torch.float32)
        torch.testing.assert_close(clip_flat(flat, 0.0), flat)

    def test_adam_direction_is_invariant_under_clipping(self):
        flat = torch.tensor([3.0, 4.0], dtype=torch.float64)
        torch.testing.assert_close(
            adam_single_step_direction(clip_flat(flat, 1.0), 1e-3),
            adam_single_step_direction(flat, 1e-3),
        )

    def test_sign_flip_fraction(self):
        reference = torch.tensor([1.0, -1.0, 1.0, -1.0])
        other = torch.tensor([1.0, -1.0, -1.0, -1.0])
        self.assertAlmostEqual(sign_flip_fraction(reference, other), 0.25)

    def test_sign_flip_fraction_is_zero_for_a_rescaled_gradient(self):
        reference = torch.tensor([1.0, -2.0, 3.0])
        self.assertEqual(sign_flip_fraction(reference, 10.0 * reference), 0.0)


class SummariseTests(unittest.TestCase):
    def test_summary_statistics(self):
        summary = summarise([1.0, 2.0, 3.0])
        self.assertAlmostEqual(summary["mean"], 2.0)
        self.assertAlmostEqual(summary["std"], 1.0)
        self.assertEqual(summary["n"], 3)

    def test_single_value_has_zero_spread(self):
        summary = summarise([5.0])
        self.assertEqual(summary["std"], 0.0)


class DistributionalSubtotalTests(unittest.TestCase):
    def test_sums_only_weighted_components_of_one_prefix(self):
        components = {
            "x_raw_swd_weighted": 0.5,
            "x_physics_swd_weighted": 0.25,
            "x_raw_swd_raw": 99.0,
            "z_raw_swd_weighted": 7.0,
            "x_reco_mse_raw": 1.0,
        }
        self.assertAlmostEqual(distributional_subtotal(components, "x"), 0.75)
        self.assertAlmostEqual(distributional_subtotal(components, "z"), 7.0)

    def test_missing_prefix_is_zero(self):
        self.assertEqual(distributional_subtotal({"z_raw_swd_weighted": 1.0}, "x"), 0.0)

    def test_diagnostic_only_components_are_excluded(self):
        # z_prior_loss logs these without adding them to the returned loss.
        components = {
            "z_component_w1_00_weighted": 0.11,
            "z_component_w1_01_weighted": 0.22,
            "z_raw_swd_weighted": 0.5,
        }
        self.assertAlmostEqual(distributional_subtotal(components, "z"), 0.5)

    def test_accepts_tensors_with_grad(self):
        tensor = torch.tensor(0.25, requires_grad=True)
        self.assertAlmostEqual(distributional_subtotal({"z_raw_swd_weighted": tensor}, "z"), 0.25)


class ReportTests(unittest.TestCase):
    def _payload(self) -> dict:
        def value_entry(count: int, mean: float, std: float) -> dict:
            return {
                "slices": count,
                "total": {"mean": 2.0, "std": std, "min": mean, "max": mean, "n": 3, "values": []},
                "distributional": {"mean": mean, "std": std, "min": mean, "max": mean, "n": 3,
                                   "values": []},
                "paired": {"mean": 2.0 - mean, "std": std, "min": mean, "max": mean, "n": 3,
                           "values": []},
                "floor_distributional": {"mean": 1.0, "std": 0.0, "min": 1.0, "max": 1.0, "n": 3,
                                         "values": []},
                "batch_draw_distributional": {"mean": mean, "std": 10.0 * std, "min": mean,
                                              "max": mean, "n": 3, "values": []},
                "batch_draw_total": {"mean": 2.0, "std": 10.0 * std, "min": mean, "max": mean,
                                     "n": 3, "values": []},
                "signal_distributional": mean - 1.0,
                "slice_noise_over_signal": std / abs(mean - 1.0),
                "slice_noise_over_batch_draw": 0.1,
                "slice_noise_over_value": std / abs(mean),
                "total_slice_noise_over_batch_draw": 0.1,
                "components": {},
            }

        return {
            "training_slices": 256,
            "criterion_sigma_ref": 0.1,
            "regions": ["jpsi"],
            "accumulation_updates": 30960,
            "value_arm": {"8": value_entry(8, 0.6, 1e-3), "256": value_entry(256, 0.5, 5e-4)},
            "gradient_arm": {
                "256": {
                    "slices": 256,
                    "loss_mean": 0.5,
                    "loss_std": 5e-4,
                    "mean_gradient_norm": 1.0,
                    "relative_deviation_median": 0.02,
                    "pairwise_cosine_median": 0.999,
                    "noise_alignment_median": 0.0,
                }
            },
            "propagation": {
                "adam_noise_1step": {"direction_norm": 1.0, "delta": {"jpsi": {
                    "mean_map_rms_logpt": 1e-5, "mean_map_median_abs_logpt": 1e-6,
                    "mass_spread_gev": 1e-6, "mass_robust_spread_gev": 1e-7,
                    "mass_outlier_fraction_5mad": 0.0,
                    "mass_bias_gev": 0.0, "mean_map_over_sigma_ref": 0.001}}},
                "sgd_noise_accumulated_random_walk": {"direction_norm": 0.5, "delta": {"jpsi": {
                    "mean_map_rms_logpt": 2e-4, "mean_map_median_abs_logpt": 1e-5,
                    "mass_spread_gev": 1e-5, "mass_robust_spread_gev": 1e-6,
                    "mass_outlier_fraction_5mad": 0.0,
                    "mass_bias_gev": 0.0, "mean_map_over_sigma_ref": 0.02}}},
                "sgd_true_1step": {"direction_norm": 0.3, "delta": {"jpsi": {
                    "mean_map_rms_logpt": 1e-3, "mean_map_median_abs_logpt": 1e-4,
                    "mass_spread_gev": 1e-2, "mass_robust_spread_gev": 1e-4,
                    "mass_outlier_fraction_5mad": 0.001,
                    "mass_bias_gev": 0.0, "mean_map_over_sigma_ref": 0.1}}},
                "adam_true_1step": {"direction_norm": 0.2, "delta": {"jpsi": {
                    "mean_map_rms_logpt": 2e-3, "mean_map_median_abs_logpt": 2e-4,
                    "mass_spread_gev": 2e-4, "mass_robust_spread_gev": 2e-5,
                    "mass_outlier_fraction_5mad": 0.0,
                    "mass_bias_gev": 0.0, "mean_map_over_sigma_ref": 0.2}}},
            },
        }

    def test_findings_state_the_criterion_and_the_verdict(self):
        lines = build_findings(self._payload())
        text = "\n".join(lines)
        self.assertIn("0.1 sigma_ref", text)
        self.assertIn("not the bottleneck", text)
        self.assertIn("256", text)
        self.assertIn("what the objective is made of", text)
        self.assertIn("sensitivity, not an accumulation", text)

    def test_findings_report_a_failure_of_the_line_when_it_happens(self):
        payload = self._payload()
        payload["propagation"]["sgd_noise_accumulated_random_walk"]["delta"]["jpsi"][
            "mean_map_over_sigma_ref"
        ] = 5.0
        text = "\n".join(build_findings(payload))
        self.assertIn("above the line", text)


class _FakeStep(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.core_noise_multiplier = 1.0
        self.tail_noise_multiplier = 0.25


class _FakeBranch(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.steps = torch.nn.ModuleList([_FakeStep()])


class _FakeModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = _FakeBranch()
        self.decoder = _FakeBranch()
        self.seen: list[tuple[float, float]] = []

    def decode(self, values):
        self.seen.append(
            (
                self.decoder.steps[0].core_noise_multiplier,
                self.decoder.steps[0].tail_noise_multiplier,
            )
        )
        return (values,)

    def set_component_noise_multipliers(self, encoder_core=0.0, encoder_tail=0.0,
                                        decoder_core=0.0, decoder_tail=0.0) -> None:
        self.encoder.steps[0].core_noise_multiplier = float(encoder_core)
        self.encoder.steps[0].tail_noise_multiplier = float(encoder_tail)
        self.decoder.steps[0].core_noise_multiplier = float(decoder_core)
        self.decoder.steps[0].tail_noise_multiplier = float(decoder_tail)


class ZeroNoiseDecodeTests(unittest.TestCase):
    def test_zero_noise_is_applied_and_the_previous_policy_is_restored(self):
        model = _FakeModel()
        values = np.arange(8, dtype=np.float32).reshape(1, 8)
        out = decode_zero_noise(model, values, batch_size=4, device=torch.device("cpu"))
        np.testing.assert_allclose(out, values.astype(np.float64))
        self.assertEqual(model.seen, [(0.0, 0.0)])
        self.assertEqual(model.decoder.steps[0].core_noise_multiplier, 1.0)
        self.assertEqual(model.decoder.steps[0].tail_noise_multiplier, 0.25)


if __name__ == "__main__":
    unittest.main()
