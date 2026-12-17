"""Reproduce the 526 archived closure numbers (release criterion R10, slow).

The paper's closure table was produced by the archived run in
results/ml/v26_meanlim/hist_validation.json: 120,000 resamples over the full
dimuon dataset.  This test reruns that chain on the full data through
scripts/04_closure.py and compares every numeric leaf against the archived
JSON (tests/data/closure_526_reference.json) using the shipped comparison
logic, which is also what reproduce.py --full does.

It is marked slow, needs the full Zenodo-scale dataset (several GB) plus the
anchor fit summary, and skips cleanly when either is absent.  Point
DIMUON_ANCHOR_FULL_DATA at a directory containing
datasets/dimuon_pairs_v1/part-*.npz and hists/anchor_mass_hists.npz; when the
variable is unset the repository's data/zenodo is used.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

_REPO_ENV = os.environ.get("DIMUON_ANCHOR_REPO")
REPO_ROOT = Path(_REPO_ENV).resolve() if _REPO_ENV else Path(__file__).resolve().parents[1]
CKPT = REPO_ROOT / "models" / "response_v26.pt"
SCRIPT = REPO_ROOT / "scripts" / "04_closure.py"
DATA_DIR = Path(__file__).resolve().parent / "data"
REFERENCE = DATA_DIR / "closure_526_reference.json"
ANCHOR_SUMMARY = DATA_DIR / "anchor_summary.json"

FULL_DATA = Path(
    os.environ.get("DIMUON_ANCHOR_FULL_DATA", REPO_ROOT / "data" / "zenodo")
)

N_RESAMPLE = 120000
KIN_CAP = 16000000
TIMEOUT_S = 7200

EXPECTED = {
    "n_numeric_leaves_archived": 526,
    "n_numeric_leaves_rerun": 527,
    "n_common_paths": 526,
    "n_identical": 526,
    "n_differing": 0,
    "n_only_archived": 0,
    "n_only_rerun": 1,
}


def _full_data_missing():
    missing = []
    if not sorted((FULL_DATA / "datasets" / "dimuon_pairs_v1").glob("part-*.npz")):
        missing.append(str(FULL_DATA / "datasets" / "dimuon_pairs_v1" / "part-*.npz"))
    if not (FULL_DATA / "hists" / "anchor_mass_hists.npz").is_file():
        missing.append(str(FULL_DATA / "hists" / "anchor_mass_hists.npz"))
    return missing


def test_full_data_closure_reproduces_the_526_archived_values(tmp_path):
    missing = _full_data_missing()
    if missing:
        pytest.skip("full closure dataset missing: " + ", ".join(missing))
    for path, what in (
        (CKPT, "delivered checkpoint models/response_v26.pt"),
        (SCRIPT, "scripts/04_closure.py"),
        (REFERENCE, "tests/data/closure_526_reference.json"),
        (ANCHOR_SUMMARY, "tests/data/anchor_summary.json"),
    ):
        if not path.is_file():
            pytest.skip(f"{what} not found: {path}")

    out_dir = tmp_path / "out"
    (out_dir / "anchoring").mkdir(parents=True)
    shutil.copyfile(ANCHOR_SUMMARY, out_dir / "anchoring" / "summary.json")

    env = dict(os.environ)
    package_dir = REPO_ROOT / "src"
    if (package_dir / "dimuon_anchor").is_dir():
        env["PYTHONPATH"] = os.pathsep.join(
            [str(package_dir), env.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
    env["DIMUON_ANCHOR_DATA"] = str(FULL_DATA)

    command = [
        sys.executable,
        str(SCRIPT),
        "--data-dir",
        str(FULL_DATA),
        "--out-dir",
        str(out_dir),
        "--ckpt",
        str(CKPT),
        "--n-resample",
        str(N_RESAMPLE),
        "--kin-cap",
        str(KIN_CAP),
        "--reference",
        str(REFERENCE),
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
            f"04_closure.py exceeded {TIMEOUT_S} s; tail:\n"
            + (exc.stdout or "")[-4000:]
        )

    tail = (completed.stdout or "")[-6000:] + (completed.stderr or "")[-6000:]
    assert completed.returncode == 0, (
        f"04_closure.py exited {completed.returncode}; tail:\n{tail}"
    )

    report_path = out_dir / "ml" / "closure_reproducibility.json"
    assert report_path.is_file(), "closure comparison report missing"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    for key, expected in EXPECTED.items():
        assert report[key] == expected, f"{key} = {report[key]!r}, expected {expected!r}"
    assert report["diffs"] == [], (
        f"numeric differences vs archived closure: {report['diffs'][:5]}"
    )
    overall = report["overall_primary"]
    assert overall["n_bins"] == 36
    assert overall["n_pass"] == 21

    closure_path = out_dir / "ml" / "v26_meanlim" / "hist_validation.json"
    closure = json.loads(closure_path.read_text(encoding="utf-8"))
    assert closure["n_resample"] == N_RESAMPLE
    assert closure["ckpt_sha256"].startswith("b70580667f2d5889")
    assert sorted(closure["regions"]) == ["jpsi", "psi2s", "ups1s", "z"]
