"""End-to-end fixture pipeline (release criterion R10).

Runs scripts/reproduce.py --fixture exactly the way a reviewer would: one
subprocess, the repository's own entry point, no monkey-patching.  The fixture
data shipped in data/fixture is a small stratified release fixture, so the
whole chain (anchor fits, response training, closure, Fisher information,
tables, figures) must complete on CPU in a few minutes.  The test skips
cleanly when the checkout is incomplete (e.g. a code-only export without the
fixture data).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ENV = os.environ.get("DIMUON_ANCHOR_REPO")
REPO_ROOT = Path(_REPO_ENV).resolve() if _REPO_ENV else Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
FIXTURE = REPO_ROOT / "data" / "fixture"

STAGES = (
    "02_fit_anchors.py",
    "03_train.py",
    "04_closure.py",
    "05_fisher.py",
    "06_tables.py",
    "07_figures.py",
    "08_seed_scatter.py",
)

ARTIFACTS = tuple(
    Path(relative)
    for relative in (
        "paper/tables/benchmark.tex",
        "paper/tables/closure.tex",
        "figures/paper/mass_response_three_regions.png",
        "figures/paper/mass_response_three_regions.pdf",
        "figures/paper/fisher_information.png",
        "figures/paper/fisher_information.pdf",
        "figures/paper/anchor_scaling.png",
        "figures/paper/anchor_scaling.pdf",
        "figures/paper/extrapolation_closure.png",
        "figures/paper/extrapolation_closure.pdf",
        "ml/seed40_closure_summary.json",
    )
)

TIMEOUT_S = 2400


def _missing_prerequisites():
    missing = []
    if not (SCRIPTS / "reproduce.py").is_file():
        missing.append("scripts/reproduce.py")
    for stage in STAGES:
        if not (SCRIPTS / stage).is_file():
            missing.append(f"scripts/{stage}")
    canonical = FIXTURE / "datasets" / "dimuon_pairs_v1"
    shards = sorted((canonical if canonical.is_dir() else FIXTURE).glob("part-*.npz"))
    if not shards:
        missing.append("data/fixture/datasets/dimuon_pairs_v1/part-*.npz")
    return missing


def test_fixture_pipeline_end_to_end(tmp_path):
    missing = _missing_prerequisites()
    if missing:
        pytest.skip("fixture pipeline prerequisites missing: " + ", ".join(missing))

    out_dir = tmp_path / "out"
    env = dict(os.environ)
    package_dir = REPO_ROOT / "src"
    if (package_dir / "dimuon_anchor").is_dir():
        env["PYTHONPATH"] = os.pathsep.join(
            [str(package_dir), env.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
    env.pop("DIMUON_ANCHOR_DATA", None)

    command = [
        sys.executable,
        str(SCRIPTS / "reproduce.py"),
        "--fixture",
        "--out-dir",
        str(out_dir),
    ]
    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"reproduce.py --fixture exceeded {TIMEOUT_S} s; tail:\n"
            + (exc.stdout or "")[-4000:]
        )

    tail = (completed.stdout or "")[-6000:] + (completed.stderr or "")[-6000:]
    assert completed.returncode == 0, (
        f"reproduce.py --fixture exited {completed.returncode}; tail:\n{tail}"
    )
    assert "stage failed" not in (completed.stderr or ""), tail

    # the staged fixture is what the stages actually consumed
    staged = out_dir / "_data" / "datasets" / "dimuon_pairs_v1"
    assert sorted(staged.glob("part-*.npz")), "no staged fixture shard under out/_data"

    missing_artifacts = [str(path) for path in ARTIFACTS if not (out_dir / path).is_file()]
    assert not missing_artifacts, (
        "pipeline completed but did not produce: " + ", ".join(missing_artifacts)
    )
    for name in ("benchmark.tex", "closure.tex"):
        path = next(out_dir.rglob(name))
        assert path.stat().st_size > 0, f"{path} is empty"

    closure_path = out_dir / "ml" / "v26_meanlim" / "hist_validation.json"
    assert closure_path.is_file(), "closure validation report missing"
    closure = json.loads(closure_path.read_text(encoding="utf-8"))
    assert closure["n_resample"] == 20000
    assert closure["regions"], "closure report has no regions"
    assert closure["overall_primary"]["n_bins"] > 0
    summary = out_dir / "ml" / "closure_uncertainties.json"
    assert summary.is_file(), "closure uncertainty summary missing"
    seed_summary = json.loads(
        (out_dir / "ml" / "seed40_closure_summary.json").read_text(encoding="utf-8")
    )
    assert seed_summary["n_seeds"] == 2, seed_summary
    assert len(seed_summary["rows"]) == 2, seed_summary
