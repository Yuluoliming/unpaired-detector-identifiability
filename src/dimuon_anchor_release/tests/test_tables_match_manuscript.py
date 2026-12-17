"""Slow test: compare generated Tables I-IV with the manuscript numbers.

The test does not train or fit anything. It reads the four table fragments that
scripts/06_tables.py --paper-tables writes into <out>/paper/tables/ and
compares every numeric token with the corresponding table in paper/main.tex.

Prerequisites (otherwise the test skips):

* DIMUON_ANCHOR_FULL_OUT: output directory of a completed full-data run
  (it must contain paper/tables/{benchmark,closure,higpt,cells}.tex), or
  DIMUON_ANCHOR_TABLES_DIR pointing directly at that directory.
* a manuscript: DIMUON_ANCHOR_MANUSCRIPT, or DIMUON_ANCHOR_PAPER, or
  <repo>/paper/main.tex in a build made with --include-manuscript.

Rows are compared by position, which the generators preserve, and only the
numeric columns are compared; row labels and the role/definition text are not.
A number matches when it agrees to the precision printed in the paper.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow

REPO = Path(os.environ.get("DIMUON_ANCHOR_REPO", Path(__file__).resolve().parents[1])).resolve()


def _first_existing(*paths: Path | None) -> Path | None:
    for path in paths:
        if path is not None and path.is_file():
            return path
    return None


def _tables_dir() -> Path | None:
    direct = os.environ.get("DIMUON_ANCHOR_TABLES_DIR")
    if direct:
        return Path(direct)
    out = os.environ.get("DIMUON_ANCHOR_FULL_OUT")
    if out:
        return Path(out) / "paper" / "tables"
    return None


TABLES = _tables_dir()
MANUSCRIPT = _first_existing(
    Path(os.environ["DIMUON_ANCHOR_MANUSCRIPT"]) if os.environ.get("DIMUON_ANCHOR_MANUSCRIPT") else None,
    Path(os.environ["DIMUON_ANCHOR_PAPER"]) if os.environ.get("DIMUON_ANCHOR_PAPER") else None,
    REPO / "paper" / "main.tex",
)

# table label -> (file name, expected row count, numeric column indices)
TABLES_SPEC = {
    "tab:benchmark": ("benchmark.tex", 8, (1, 2, 3, 4)),
    "tab:closure": ("closure.tex", 6, (1, 2, 3, 4)),
    "tab:higpt": ("higpt.tex", 6, (1, 2, 3, 4)),
    "tab:cells": ("cells.tex", 8, (2,)),
}

_NUMBER = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def _tabular_rows(text: str) -> list[list[str]]:
    """Rows between the first midrule and bottomrule of a tabular block."""
    start = text.index(r"\begin{tabular}")
    top = text.index(r"\toprule", start)
    first_mid = text.index(r"\midrule", top)
    bottom = text.index(r"\bottomrule", first_mid)
    body = text[first_mid + len(r"\midrule"): bottom]
    rows: list[list[str]] = []
    for chunk in body.split(r"\\"):
        chunk = chunk.strip()
        if not chunk:
            continue
        chunk = re.sub(r"\\(?:midrule|hline|toprule|bottomrule)\b", "", chunk).strip()
        if "&" not in chunk:
            continue
        rows.append([cell.strip() for cell in chunk.split("&")])
    return rows


def _paper_rows(manuscript: str, label: str) -> list[list[str]]:
    pos = manuscript.index(r"\label{" + label + "}")
    start = manuscript.rfind(r"\begin{table", 0, pos)
    end = manuscript.index(r"\end{table}", pos)
    return _tabular_rows(manuscript[start:end])


def _numbers(cell: str) -> list[str]:
    return [token.replace(",", "") for token in _NUMBER.findall(cell)]


def _tolerance(token: str) -> float:
    decimals = len(token.split(".", 1)[1]) if "." in token else 0
    return 0.5 * 10.0 ** (-decimals)


def _check_numeric_rows(
    label: str,
    paper_rows: list[list[str]],
    generated_rows: list[list[str]],
    expected_rows: int,
    numeric_columns: tuple[int, ...],
) -> None:
    assert len(paper_rows) == expected_rows, f"{label}: manuscript has {len(paper_rows)} rows"
    assert len(generated_rows) == expected_rows, f"{label}: generated table has {len(generated_rows)} rows"
    for row_index, (paper_row, generated_row) in enumerate(zip(paper_rows, generated_rows)):
        for column in numeric_columns:
            paper = _numbers(paper_row[column])
            generated = _numbers(generated_row[column])
            assert len(paper) == len(generated), (
                f"{label} row {row_index + 1} column {column}: "
                f"manuscript tokens {paper}, generated tokens {generated}"
            )
            for paper_token, generated_token in zip(paper, generated):
                tolerance = _tolerance(paper_token) + 1e-12
                assert abs(float(paper_token) - float(generated_token)) <= tolerance, (
                    f"{label} row {row_index + 1} column {column}: "
                    f"manuscript {paper_token} vs generated {generated_token} "
                    f"(tolerance {tolerance:g})"
                )


def test_tables_match_manuscript() -> None:
    if MANUSCRIPT is None:
        pytest.skip("manuscript not found (set DIMUON_ANCHOR_MANUSCRIPT or build with --include-manuscript)")
    if TABLES is None:
        pytest.skip("full-run table directory not given (set DIMUON_ANCHOR_FULL_OUT or DIMUON_ANCHOR_TABLES_DIR)")
    missing = [name for name, _, _ in TABLES_SPEC.values() if not (TABLES / name).is_file()]
    if missing:
        pytest.skip(f"generated tables missing under {TABLES}: {', '.join(sorted(missing))}")

    manuscript = MANUSCRIPT.read_text(encoding="utf-8")
    for label, (name, expected_rows, numeric_columns) in TABLES_SPEC.items():
        generated = (TABLES / name).read_text(encoding="utf-8")
        _check_numeric_rows(
            label,
            _paper_rows(manuscript, label),
            _tabular_rows(generated),
            expected_rows,
            numeric_columns,
        )
