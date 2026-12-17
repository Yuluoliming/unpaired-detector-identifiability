#!/usr/bin/env python
"""Contract tests for the read-only validation re-scorer.

These pin the noise-policy resolution; the validation pass itself is the
trainer's code path and is covered by the joint tests. No data or GPU needed.

F04 (audit_eval.md): ``--noise native`` must use the checkpoint's DECODER
multipliers. ``joint_trainer._checkpoint`` keeps the legacy ``core``/``tail``
pair as the ENCODER values, so a split-noise checkpoint would otherwise be
re-scored at the wrong noise level.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (REPO_ROOT, Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
                  Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from rescore_validation import (  # noqa: E402
    _NATIVE_DEFAULT_CORE,
    _NATIVE_DEFAULT_TAIL,
    _decoder_native_multipliers,
    _noise_spec,
)


def _args(**kwargs) -> argparse.Namespace:
    defaults = {"noise": "native", "core": None, "tail": None}
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


class NoiseSpecTests(unittest.TestCase):
    CHECKPOINT = {
        "noise_multipliers": {
            "core": 1.0,
            "tail": 0.5,
            "encoder_core": 1.0,
            "encoder_tail": 0.5,
            "decoder_core": 1.0,
            "decoder_tail": 0.5,
        }
    }

    def test_native_uses_the_checkpoint_recorded_pair(self):
        self.assertEqual(_noise_spec(_args(noise="native"), self.CHECKPOINT),
                         {"core": 1.0, "tail": 0.5})

    def test_native_uses_decoder_multipliers_on_a_split_noise_checkpoint(self):
        checkpoint = {
            "noise_multipliers": {
                # legacy pair = encoder values
                "core": 0.0,
                "tail": 0.0,
                "encoder_core": 0.0,
                "encoder_tail": 0.0,
                "decoder_core": 1.0,
                "decoder_tail": 0.25,
            }
        }
        self.assertEqual(
            _noise_spec(_args(noise="native"), checkpoint),
            {"core": 1.0, "tail": 0.25},
        )

    def test_native_falls_back_to_legacy_with_a_warning(self):
        checkpoint = {"noise_multipliers": {"core": 0.5, "tail": 0.125}}
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            spec = _noise_spec(_args(noise="native"), checkpoint)
        self.assertEqual(spec, {"core": 0.5, "tail": 0.125})
        text = buffer.getvalue()
        self.assertIn("warning: checkpoint records no decoder_core", text)
        self.assertIn("warning: checkpoint records no decoder_tail", text)

    def test_native_absent_keys_use_the_operating_point_defaults(self):
        self.assertEqual(
            _decoder_native_multipliers({}),
            {"core": _NATIVE_DEFAULT_CORE, "tail": _NATIVE_DEFAULT_TAIL},
        )
        # Unified with d3b/scorecard: an absent tail is 1.0, not 0.0.
        self.assertEqual(_NATIVE_DEFAULT_CORE, 1.0)
        self.assertEqual(_NATIVE_DEFAULT_TAIL, 1.0)

    def test_zero_is_explicit(self):
        self.assertEqual(_noise_spec(_args(noise="zero"), self.CHECKPOINT),
                         {"core": 0.0, "tail": 0.0})

    def test_explicit_accepts_a_single_side(self):
        spec = _noise_spec(_args(noise="explicit", core=0.7), self.CHECKPOINT)
        self.assertEqual(spec, {"core": 0.7})

    def test_explicit_without_values_is_rejected(self):
        with self.assertRaises(SystemExit):
            _noise_spec(_args(noise="explicit"), self.CHECKPOINT)


if __name__ == "__main__":
    unittest.main()
