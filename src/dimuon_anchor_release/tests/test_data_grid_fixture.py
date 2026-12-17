"""Grid classification of the delivered pair sample.

An earlier data audit found that the full data sample contains pairs whose mean
pT is at or above the 200 GeV top grid edge, so a "drop out-of-grid" policy is
not a no-op on data and the corresponding change was stopped.  This test pins
the current classification on the committed fixture: no muon-level or eta
acceptance violation, only the upstream mean-pT edge class.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import FIXTURE_DIR, require, repo_env


def _run(data_dir, out):
    cmd = [sys.executable, "-m", "dimuon_anchor.data_grid_check",
           "--data-dir", str(data_dir), "--out", str(out)]
    return subprocess.run(cmd, capture_output=True, text=True, env=repo_env())


def _write_pairs(path, pt1, pt2, eta1, eta2, mass):
    np.savez(path, pt1=np.asarray(pt1, dtype=np.float32),
             pt2=np.asarray(pt2, dtype=np.float32),
             eta1=np.asarray(eta1, dtype=np.float32),
             eta2=np.asarray(eta2, dtype=np.float32),
             m=np.asarray(mass, dtype=np.float32))


def test_in_grid_sample_is_clean(tmp_path):
    shard = tmp_path / "part-0000.npz"
    _write_pairs(shard, [10.0, 25.0], [12.0, 30.0], [0.2, -1.0], [0.4, 0.5],
                 [3.09, 9.46])
    out = tmp_path / "grid.json"
    proc = _run(tmp_path, out)
    assert proc.returncode == 0, proc.stderr
    report = json.loads(out.read_text())
    assert report["all_zero"] is True


def test_committed_fixture_only_has_the_top_edge_class(tmp_path):
    fixture = FIXTURE_DIR / "datasets" / "dimuon_pairs_v1"
    require(fixture / "part-0000.npz", "committed fixture shard")
    out = tmp_path / "grid.json"
    proc = _run(fixture, out)
    # data_grid_check exits 1 when any class is nonzero; that is the H1 fact.
    assert proc.returncode in (0, 1), proc.stderr
    report = json.loads(out.read_text())
    assert report["all_zero"] is False
    assert set(report["nonzero"]) == {"jpsi", "psi2s"}
    for region, row in report["nonzero"].items():
        assert set(row) == {"mean_pt_at_or_above_grid_hi"}, (region, row)
        assert row["mean_pt_at_or_above_grid_hi"] > 0
    for region, row in report["regions"].items():
        assert row["any_muon_pt_below_min"] == 0
        assert row["any_muon_abs_eta_at_or_above_max"] == 0
        assert row["mean_pt_below_min"] == 0
        assert row["mean_abs_eta_at_or_above_max"] == 0
