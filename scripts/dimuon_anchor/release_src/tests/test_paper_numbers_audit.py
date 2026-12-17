"""End-to-end paper-number audit on the exported repository.

The audit needs two inputs that are not part of the default export:

* the manuscript, copied by the build with --include-manuscript;
* the array files under DIMUON_ANCHOR_DATA (the Zenodo deposit).

The test skips with an explicit reason when either input is absent.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

_REPO_ENV = os.environ.get("DIMUON_ANCHOR_REPO")
REPO_ROOT = Path(_REPO_ENV).resolve() if _REPO_ENV else Path(__file__).resolve().parents[1]
AUDIT = REPO_ROOT / "paper_numbers" / "check_paper_numbers.py"
PAPER = REPO_ROOT / "paper" / "main.tex"
EXPECTED = {
    "OK": 1110,
    "MISMATCH": 0,
    "UNSOURCED": 0,
    "STRUCTURAL": 183,
    "UNMAPPED": 0,
    "STALE_ANCHOR": 0,
    "SOURCE_ERROR": 0,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def test_paper_number_audit(tmp_path: Path) -> None:
    if not PAPER.exists():
        pytest.skip(
            "paper/main.tex not found: build the export with --include-manuscript "
            "to run the paper-number audit"
        )
    if not AUDIT.exists():
        pytest.skip("paper_numbers/check_paper_numbers.py not found: %s" % AUDIT)
    data_root = Path(os.environ.get("DIMUON_ANCHOR_DATA", REPO_ROOT / "data" / "zenodo"))
    for relative, what in (
        ("hists/anchor_mass_hists.npz", "anchor histograms in DIMUON_ANCHOR_DATA"),
        ("datasets/dimuon_pairs_v1/part-0000.npz", "pair shards in DIMUON_ANCHOR_DATA"),
    ):
        if not (data_root / relative).exists():
            pytest.skip("%s not found under %s" % (what, data_root))

    env = dict(os.environ)
    env["DIMUON_ANCHOR_DATA"] = str(data_root)
    env["DIMUON_ANCHOR_OUT"] = str(tmp_path / "audit")
    # Exercise the documented public defaults: sources from paper_numbers/sources,
    # manuscript from paper/main.tex.
    for key in ("DIMUON_ANCHOR_SOURCES", "DIMUON_ANCHOR_PAPER"):
        env.pop(key, None)

    proc = subprocess.run(
        [sys.executable, str(AUDIT)],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )
    assert proc.returncode == 0, (
        "paper-number audit failed with exit %d\nstdout:\n%s\nstderr:\n%s"
        % (proc.returncode, proc.stdout[-4000:], proc.stderr[-4000:])
    )
    lines = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    assert lines, "audit printed no JSON summary:\n" + proc.stdout[-2000:]
    counts = json.loads(lines[-1])
    assert counts == EXPECTED, "unexpected audit counts: %r" % (counts,)

    result = tmp_path / "audit" / "paper_numbers" / "check_result.json"
    assert result.exists(), "audit did not write %s" % result
    payload = json.loads(result.read_text(encoding="utf-8"))
    assert payload["counts"] == EXPECTED
    assert payload["paper_sha256"] == _sha256(PAPER)
    assert payload["map"].endswith("number_map.yaml")
