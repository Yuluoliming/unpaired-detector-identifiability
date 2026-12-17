"""Unit tests for the training-path config fixes (task-8, audit F03/F08/F09).

Covers the pure helpers added to ``scripts_joint/run_joint.py`` and
``scripts_joint/joint_train_utils.py``:

* ``resolve_eval_noise_override`` - the final-evaluation noise override must
  override the DECODER component only and must keep every other configured
  multiplier, instead of dropping the per-component keys and zeroing whatever
  was not passed on the CLI (audit finding F03).
* ``warn_unused_joint_config_keys`` - config keys the permissive merge accepts
  but the joint path never reads are named in a warning, never silently
  ignored (audit findings F08/F09). Warning-only: historical configs must load.
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from joint_metrics import resolve_noise_multipliers  # noqa: E402
from joint_train_utils import warn_unused_joint_config_keys  # noqa: E402
from run_joint import (  # noqa: E402
    _loss_stats_cache_dir,
    build_loss_factories,
    resolve_eval_noise_override,
)


def _per_component_config() -> dict:
    """The final-evaluation noise block the live joint configs actually ship."""
    return {
        "noise_multipliers": {
            "encoder_core": 0.0,
            "encoder_tail": 0.0,
            "decoder_core": 1.0,
            "decoder_tail": 0.25,
        },
        "batch_size": 4096,
        "seed": 20260821,
    }


class EvalNoiseOverrideTests(unittest.TestCase):
    """F03: the CLI override must not silently change other noise components."""

    def test_neither_flag_is_a_noop(self):
        final_cfg = _per_component_config()
        expected = resolve_noise_multipliers(final_cfg["noise_multipliers"])
        self.assertEqual(resolve_eval_noise_override(final_cfg, None, None), expected)

    def test_only_core_keeps_the_configured_decoder_tail(self):
        resolved = resolve_eval_noise_override(_per_component_config(), 0.5, None)
        self.assertEqual(resolved["decoder_core"], 0.5)
        self.assertEqual(resolved["decoder_tail"], 0.25)  # the old bug zeroed this
        self.assertEqual(resolved["encoder_core"], 0.0)
        self.assertEqual(resolved["encoder_tail"], 0.0)

    def test_only_tail_keeps_the_configured_decoder_core(self):
        resolved = resolve_eval_noise_override(_per_component_config(), None, 0.75)
        self.assertEqual(resolved["decoder_core"], 1.0)
        self.assertEqual(resolved["decoder_tail"], 0.75)
        self.assertEqual(resolved["encoder_core"], 0.0)
        self.assertEqual(resolved["encoder_tail"], 0.0)

    def test_both_flags_override_both_decoder_sides(self):
        resolved = resolve_eval_noise_override(_per_component_config(), 2.0, 0.5)
        self.assertEqual(resolved["decoder_core"], 2.0)
        self.assertEqual(resolved["decoder_tail"], 0.5)
        self.assertEqual(resolved["encoder_core"], 0.0)
        self.assertEqual(resolved["encoder_tail"], 0.0)

    def test_encoder_policy_is_never_changed_by_the_decoder_flags(self):
        final_cfg = {
            "noise_multipliers": {
                "encoder_core": 0.7,
                "encoder_tail": 0.3,
                "decoder_core": 1.0,
                "decoder_tail": 0.25,
            }
        }
        resolved = resolve_eval_noise_override(final_cfg, 3.0, 1.0)
        self.assertEqual(resolved["encoder_core"], 0.7)
        self.assertEqual(resolved["encoder_tail"], 0.3)
        self.assertEqual(resolved["decoder_core"], 3.0)
        self.assertEqual(resolved["decoder_tail"], 1.0)

    def test_a_shared_core_tail_config_is_expanded_before_the_override(self):
        final_cfg = {"noise_multipliers": {"core": 0.5, "tail": 0.1}}
        resolved = resolve_eval_noise_override(final_cfg, 2.0, None)
        self.assertEqual(resolved["encoder_core"], 0.5)
        self.assertEqual(resolved["encoder_tail"], 0.1)
        self.assertEqual(resolved["decoder_core"], 2.0)
        self.assertEqual(resolved["decoder_tail"], 0.1)

    def test_missing_config_defaults_only_the_untouched_components_to_zero(self):
        resolved = resolve_eval_noise_override({}, 1.0, None)
        self.assertEqual(resolved["decoder_core"], 1.0)
        self.assertEqual(resolved["decoder_tail"], 0.0)
        self.assertEqual(resolved["encoder_core"], 0.0)
        self.assertEqual(resolved["encoder_tail"], 0.0)

    def test_none_final_config_resolves_the_deterministic_policy(self):
        resolved = resolve_eval_noise_override(None, None, None)
        self.assertEqual(
            resolved,
            {
                "encoder_core": 0.0,
                "encoder_tail": 0.0,
                "decoder_core": 0.0,
                "decoder_tail": 0.0,
            },
        )

    def test_a_negative_override_is_rejected(self):
        with self.assertRaises(ValueError):
            resolve_eval_noise_override(_per_component_config(), -1.0, None)
        with self.assertRaises(ValueError):
            resolve_eval_noise_override(_per_component_config(), None, float("nan"))

    def test_the_returned_mapping_has_all_four_components(self):
        resolved = resolve_eval_noise_override(_per_component_config(), None, None)
        self.assertEqual(
            set(resolved),
            {"encoder_core", "encoder_tail", "decoder_core", "decoder_tail"},
        )
        self.assertTrue(all(isinstance(value, float) for value in resolved.values()))


def _silent_key_config() -> dict:
    """A synthetic resolved config carrying two of the unread keys (F08/F09)."""
    return {
        "run_name": "synthetic",
        "stages": [{"name": "synthetic_stage1", "epochs": 1, "rho": 0}],
        "metrics": {"latent_mass_core_fraction": {"enabled": True}},
    }


class UnusedConfigKeyWarningTests(unittest.TestCase):
    """F08/F09: unread keys are reported by name, loudly but not fatally."""

    def test_two_unread_keys_are_reported_and_logged(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            messages = warn_unused_joint_config_keys(_silent_key_config())
        self.assertGreaterEqual(len(messages), 2)
        joined = "\n".join(messages)
        self.assertIn("metrics", joined)
        self.assertIn("rho", joined)
        for message in messages:
            self.assertIn("no effect on the joint training path", message)
        stdout = captured.getvalue()
        self.assertIn("[config]", stdout)
        self.assertIn("metrics", stdout)

    def test_a_clean_config_reports_nothing(self):
        captured = io.StringIO()
        with redirect_stdout(captured):
            messages = warn_unused_joint_config_keys(
                {"stages": [{"name": "s1", "epochs": 1}]}
            )
        self.assertEqual(messages, [])
        self.assertEqual(captured.getvalue(), "")

    def test_the_runner_log_hook_is_used(self):
        collected: list[str] = []
        messages = warn_unused_joint_config_keys(
            _silent_key_config(), log=collected.append
        )
        self.assertEqual(collected, messages)

    def test_checkpoint_selection_mode_is_reported(self):
        messages = warn_unused_joint_config_keys(
            {
                "stages": [{"name": "s1", "epochs": 1}],
                "checkpoint_selection": {"mode": "worst_region_rms"},
            }
        )
        self.assertTrue(any("checkpoint_selection.mode" in m for m in messages))

    def test_top_level_selection_block_is_reported(self):
        messages = warn_unused_joint_config_keys(
            {"stages": [{"name": "s1", "epochs": 1}], "selection": {"score": {}}}
        )
        self.assertTrue(
            any(m.startswith("[config] selection ") for m in messages), messages
        )

    def test_loss_keys_are_reported(self):
        config = {
            "stages": [{"name": "s1", "epochs": 1}],
            "checkpoint_selection": {"base_loss_weight": 0.0},
            "loss": {
                "decoder_num_noise_samples": 1,
                "pair_swd_weight": 0.5,
                "selection_score": {"x_sim": 1.0},
            },
        }
        messages = warn_unused_joint_config_keys(config)
        joined = "\n".join(messages)
        self.assertIn("decoder_num_noise_samples", joined)
        self.assertIn("pair_swd_weight", joined)
        self.assertIn("selection_score", joined)

    def test_selection_score_is_not_reported_when_it_drives_base_loss(self):
        config = {
            "stages": [{"name": "s1", "epochs": 1}],
            "checkpoint_selection": {"base_loss_weight": 2.0},
            "loss": {"selection_score": {"x_sim": 1.0}},
        }
        messages = warn_unused_joint_config_keys(config)
        self.assertFalse(any("selection_score" in m for m in messages))

    def test_pair_swd_weight_is_not_reported_in_vanilla_mode(self):
        config = {
            "stages": [{"name": "s1", "epochs": 1}],
            "loss": {"pair_swd_weight": 0.5, "vanilla_swae": True},
        }
        messages = warn_unused_joint_config_keys(config)
        self.assertFalse(any("pair_swd_weight" in m for m in messages))

    def test_loss_num_slices_is_reported_when_a_stage_overrides_it(self):
        config = {
            "stages": [{"name": "s1", "epochs": 1, "num_slices": 256}],
            "loss": {"num_slices": 512},
        }
        messages = warn_unused_joint_config_keys(config)
        self.assertTrue(any("num_slices" in m and "overridden" in m for m in messages))

    def test_model_class_is_reported(self):
        config = {
            "stages": [{"name": "s1", "epochs": 1}],
            "model": {"class": "joint_cylindrical_residual"},
        }
        messages = warn_unused_joint_config_keys(config)
        self.assertTrue(any("model.class" in m for m in messages))

    def test_a_real_live_config_warns_without_failing(self):
        # The Run H config inherits the SOTA-era knobs; loading it must stay
        # possible and the warning pass must not raise on a real config.
        from cms_data import load_config

        config = load_config(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\configs_joint") / "cms_Joint_runH.yaml")
        captured = io.StringIO()
        with redirect_stdout(captured):
            messages = warn_unused_joint_config_keys(config)
        self.assertGreaterEqual(len(messages), 1)
        self.assertIn("rho", captured.getvalue())


def _synthetic_pair_array(n: int, *, scale: float, seed: int) -> np.ndarray:
    """[n, 8] two-muon four-vectors with finite, physical-ish kinematics."""
    rng = np.random.default_rng(seed)
    px = rng.normal(0.0, 20.0 * scale, n)
    py = rng.normal(0.0, 20.0 * scale, n)
    pz = rng.normal(0.0, 40.0 * scale, n)
    energy = np.sqrt(px * px + py * py + pz * pz + 0.1056583755**2)
    muon = np.stack([px, py, pz, energy], axis=1)
    other = muon + rng.normal(0.0, 0.5, muon.shape)
    return np.concatenate([muon, other], axis=1).astype(np.float32)


def _loss_factory_config(cache_root: Path) -> dict:
    return {
        "paths": {"cache_root": str(cache_root)},
        "region_order": ["jpsi"],
        "regions": {"jpsi": {"loss": {}}},
        "loss": {},
        "model": {"daughter_masses": [0.1056583755, 0.1056583755]},
        "scoring_rule": {},
    }


class LossStatsCacheWiringTests(unittest.TestCase):
    """The content-addressed statistics cache is wired into every loss factory."""

    def test_build_loss_factories_passes_the_shared_cache_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_root = Path(tmp)
            config = _loss_factory_config(cache_root)
            arrays = {
                "jpsi": {
                    "x_train": _synthetic_pair_array(48, scale=1.0, seed=1),
                    "z_train": _synthetic_pair_array(48, scale=1.2, seed=2),
                }
            }
            factories = build_loss_factories(config, arrays)
            factory = factories["jpsi"]
            expected = cache_root / ".loss_stats"
            self.assertEqual(Path(factory.x_space._stats_cache_dir), expected)
            self.assertEqual(Path(factory.z_space._stats_cache_dir), expected)
            # A first build is a miss that writes one entry per space.
            self.assertFalse(factory.x_space.stats_cache_hit)
            self.assertFalse(factory.z_space.stats_cache_hit)
            cached = sorted(expected.glob("*.npz"))
            self.assertEqual(len(cached), 2)

            # A second factory over the same arrays must hit the cache and
            # reproduce the same normalisation statistics.
            again = build_loss_factories(config, arrays)["jpsi"]
            self.assertTrue(again.x_space.stats_cache_hit)
            self.assertTrue(again.z_space.stats_cache_hit)
            for key in ("raw_mean", "raw_std", "mass_mean", "mass_std"):
                np.testing.assert_array_equal(
                    np.asarray(getattr(factory.x_space, key)),
                    np.asarray(getattr(again.x_space, key)),
                    err_msg=key,
                )

    def test_cache_dir_prefers_cache_root_then_output_root(self):
        cache_root = Path("C:/tmp/cache_root")
        output_root = Path("C:/tmp/output_root")
        self.assertEqual(
            _loss_stats_cache_dir({"paths": {"cache_root": str(cache_root)}}),
            cache_root / ".loss_stats",
        )
        self.assertEqual(
            _loss_stats_cache_dir({"paths": {"output_root": str(output_root)}}),
            output_root / ".region_cache" / ".loss_stats",
        )
        self.assertIsNone(_loss_stats_cache_dir({"paths": {}}))
        self.assertIsNone(_loss_stats_cache_dir({}))

    def test_missing_paths_disables_the_cache_without_failing(self):
        config = {
            "region_order": ["jpsi"],
            "regions": {"jpsi": {"loss": {}}},
            "loss": {},
            "model": {"daughter_masses": [0.1056583755, 0.1056583755]},
            "scoring_rule": {},
        }
        arrays = {
            "jpsi": {
                "x_train": _synthetic_pair_array(16, scale=1.0, seed=3),
                "z_train": _synthetic_pair_array(16, scale=1.2, seed=4),
            }
        }
        factory = build_loss_factories(config, arrays)["jpsi"]
        self.assertIsNone(factory.x_space._stats_cache_dir)
        self.assertFalse(factory.x_space.stats_cache_hit)


if __name__ == "__main__":
    unittest.main()
