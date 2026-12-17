"""The paper-number audit entry point runs in all three supported modes.

The exported checker is used in three environments: a public checkout with no
manuscript (it must fail cleanly, not raise), a checkout pointed at an external
source tree, and the same tree with an explicitly supplied manuscript.  A
missing default must never surface as a NameError at import time.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "paper_numbers" / "check_paper_numbers.py"
EXTRACT = REPO_ROOT / "paper_numbers" / "extract_paper_numbers.py"

MAP = """meta:
  paper: paper/main.tex
quantities:
  value:
    category: result
    description: test value
    expr: "5.0"
occurrences:
  - quantity: value
    anchor: "The value is 5."
    text: "5"
    nth: 1
    round: auto
    section: Test
"""

PAPER = r"""\documentclass{article}
\begin{document}
The value is 5.
\begin{thebibliography}{0}
\end{thebibliography}
\end{document}
"""


def make_tree(tmp_path: Path) -> Path:
    """A miniature repository holding the generated audit pair."""
    root = tmp_path / "repo"
    pn = root / "paper_numbers"
    pn.mkdir(parents=True)
    shutil.copy2(SCRIPT, pn / SCRIPT.name)
    shutil.copy2(EXTRACT, pn / EXTRACT.name)
    (pn / "number_map.yaml").write_text(MAP, encoding="utf-8")
    (pn / "GENERATORS.yaml").write_text("{}\n", encoding="utf-8")
    (root / "paper").mkdir()
    (root / "paper" / "main.tex").write_text(PAPER, encoding="utf-8")
    (pn / "sources").mkdir()
    return root


def run_check(root: Path, out: Path, sources: Path | None, paper: Path | None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DIMUON_ANCHOR_")}
    env["DIMUON_ANCHOR_OUT"] = str(out)
    if sources is not None:
        env["DIMUON_ANCHOR_SOURCES"] = str(sources)
    if paper is not None:
        env["DIMUON_ANCHOR_PAPER"] = str(paper)
    return subprocess.run(
        [sys.executable, str(root / "paper_numbers" / "check_paper_numbers.py")],
        cwd=root, env=env, capture_output=True, text=True, timeout=120,
    )


def assert_wrote(out: Path):
    pn = out / "paper_numbers"
    for name in ("check_result.json", "check_report.md", "occurrences.csv",
                 "occurrences_pos.json", "extraction_summary.json"):
        assert (pn / name).is_file(), f"missing {name}"
    result = json.loads((pn / "check_result.json").read_text(encoding="utf-8"))
    assert result["counts"]["OK"] == 1
    assert result["counts"]["MISMATCH"] == 0


@pytest.mark.skipif(not SCRIPT.is_file(), reason="generated audit entry not present")
def test_audit_public_defaults(tmp_path):
    root = make_tree(tmp_path)
    proc = run_check(root, tmp_path / "out_default", None, None)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert_wrote(tmp_path / "out_default")


@pytest.mark.skipif(not SCRIPT.is_file(), reason="generated audit entry not present")
def test_audit_sources_only(tmp_path):
    root = make_tree(tmp_path)
    proc = run_check(root, tmp_path / "out_sources", root, None)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert_wrote(tmp_path / "out_sources")


@pytest.mark.skipif(not SCRIPT.is_file(), reason="generated audit entry not present")
def test_audit_sources_and_paper(tmp_path):
    root = make_tree(tmp_path)
    other = tmp_path / "elsewhere" / "main.tex"
    other.parent.mkdir()
    other.write_text(PAPER, encoding="utf-8")
    proc = run_check(root, tmp_path / "out_both", root, other)
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert_wrote(tmp_path / "out_both")
