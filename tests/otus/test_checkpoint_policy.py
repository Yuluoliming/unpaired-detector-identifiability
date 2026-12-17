"""Contract tests for the eval checkpoint rule (audit_eval.md F01).

`mean_map_pair_read.py` used to fall back to `best_model.pt` / `last_model.pt`
when the requested epoch-tagged checkpoint was absent, which silently
mislabelled a matched-epoch read (memory.md section 1.72 F). These tests pin the
replacement contract: exactly one epoch-tagged checkpoint, or a hard error, and
the produced JSON records which checkpoint was actually used.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (
    REPO_ROOT,
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

import mean_map_pair_read as mm  # noqa: E402


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"checkpoint placeholder")
    return path


class ResolveEpochCheckpointTests(unittest.TestCase):
    def test_exact_epoch_checkpoint_is_selected(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            wanted = _touch(directory / "best_Run_stage2_epoch60.pt")
            _touch(directory / "best_Run_stage2_epoch160.pt")
            _touch(directory / "best_model.pt")
            _touch(directory / "last_model.pt")
            self.assertEqual(mm.resolve_epoch_checkpoint(directory, 60), wanted)

    def test_missing_epoch_is_a_hard_error_even_when_best_model_exists(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            _touch(directory / "best_model.pt")
            _touch(directory / "last_model.pt")
            with self.assertRaises(FileNotFoundError) as caught:
                mm.resolve_epoch_checkpoint(directory, 180)
            message = str(caught.exception)
            self.assertIn("no epoch-tagged checkpoint", message)
            self.assertIn("refusing to substitute", message)

    def test_ambiguous_epoch_is_an_error(self):
        with tempfile.TemporaryDirectory() as raw:
            directory = Path(raw)
            _touch(directory / "a_epoch60.pt")
            _touch(directory / "b_epoch60.pt")
            with self.assertRaises(RuntimeError):
                mm.resolve_epoch_checkpoint(directory, 60)

    def test_checkpoint_for_uses_the_configured_root(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            run_dir = root / "outputs" / "cms_Joint" / "Run_X"
            wanted = _touch(run_dir / "stage1_epoch20.pt")
            _touch(run_dir / "best_model.pt")
            with mock.patch.object(mm, "REPO_ROOT", root):
                self.assertEqual(mm.checkpoint_for("Run_X", 20), wanted)
                with self.assertRaises(FileNotFoundError):
                    mm.checkpoint_for("Run_X", 999)

    def test_measure_errors_before_loading_a_model(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "outputs" / "cms_Joint" / "Run_X").mkdir(parents=True)
            pairs = np.zeros((4, 2, 4), dtype=np.float32)
            edges = np.array([9.0, 9.1, 9.2], dtype=np.float64)
            in_signal = np.array([True, False, True, False])
            with mock.patch.object(mm, "REPO_ROOT", root), mock.patch.object(
                mm, "load_frozen_model", side_effect=AssertionError("must not load")
            ):
                with self.assertRaises(FileNotFoundError):
                    mm.measure("x", "Run_X", pairs, edges, "cpu", in_signal, 60)


def _write_history(run_dir: Path, rows: int) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "history.json").write_text(
        json.dumps([{"global_epoch": index + 1} for index in range(rows)]),
        encoding="utf-8",
    )


class MainThreadsTheRequestedEpochTests(unittest.TestCase):
    """main() must pass `--epoch` to measure() and record it in the JSON."""

    def test_main_passes_epoch_and_writes_provenance(self):
        import h5py

        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            run_root = root / "outputs" / "cms_Joint"
            for run in list(mm.PAIR.values()) + list(mm.REFERENCE.values()):
                _write_history(run_root / run, rows=100)
            prior = root / "upsilon_prior.hdf5"
            with h5py.File(prior, "w") as handle:
                handle.create_dataset("FDL/zData", data=np.zeros((20, 8), dtype=np.float32))
                handle.create_dataset("FDL/component_id", data=np.zeros(20, dtype=np.int64))
            output_dir = root / "out"

            calls: list[tuple[str, int]] = []

            def fake_measure(label, run, all_data, edges, device, in_signal, epoch):
                calls.append((run, epoch))
                return {
                    "label": label, "run": run,
                    "checkpoint": f"{run}_epoch{epoch}.pt",
                    "checkpoint_path": f"/tmp/{run}_epoch{epoch}.pt",
                    "requested_epoch": int(epoch),
                    "checkpoint_global_epoch": int(epoch),
                    "checkpoint_stage": "stage2",
                    "injected": 0.01, "injected_over_target": 1.0,
                    "peak_gev": 0.08, "peak_over_cms": 0.95, "chi2_per_dof": 2.0,
                    "median_mass_gev": 9.45, "signal_only_peak_gev": 0.1,
                    "purity": 0.5, "retention": 0.9, "K_peak_over_injected": 6.0,
                }

            argv = [
                "mean_map_pair_read.py", "--epoch", "60", "--events", "10",
                "--device", "cpu", "--output-dir", str(output_dir),
            ]
            with mock.patch.object(mm, "REPO_ROOT", root), mock.patch.object(
                mm, "UPSILON", prior
            ), mock.patch.object(mm, "measure", side_effect=fake_measure), mock.patch.object(
                sys, "argv", argv
            ):
                self.assertEqual(mm.main(), 0)

            self.assertTrue(calls)
            self.assertTrue(all(epoch == 60 for _run, epoch in calls))
            payload = json.loads(
                (output_dir / "pair_read_epoch60.json").read_text(encoding="utf-8")
            )
            self.assertEqual(payload["requested_epoch"], 60)
            self.assertIn("exact epoch-tagged checkpoint", payload["checkpoint_rule"])
            self.assertEqual(len(payload["rows"]), len(mm.PAIR) + len(mm.REFERENCE))
            for row in payload["rows"]:
                self.assertEqual(row["requested_epoch"], 60)
                self.assertIn("checkpoint_path", row)


if __name__ == "__main__":
    unittest.main()
