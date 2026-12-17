"""Smoke test: both notebooks' regeneration cell must work from any CWD.

Runs the code cell of `explain_plots.ipynb` and `en/explain_plots_en.ipynb` from
the repository root, from `plots1006/` and from `plots1006/en/`, and asserts that
each one resolves and runs its plotting script. Exit code 1 on any failure.

    python scaffold/plots1006/selftest_notebooks.py
"""

from __future__ import annotations

import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

CASES = [
    (HERE / "en" / "explain_plots_en.ipynb", ROOT),
    (HERE / "en" / "explain_plots_en.ipynb", HERE / "en"),
    (HERE / "explain_plots.ipynb", ROOT),
    (HERE / "explain_plots.ipynb", HERE),
]


def run_case(notebook: Path, cwd: Path) -> tuple[bool, str]:
    nb = nbformat.read(notebook, as_version=4)
    cells = [c.source for c in nb.cells if c.cell_type == "code"]
    if not cells:
        return False, "no code cell"
    previous = Path.cwd()
    buffer = io.StringIO()
    try:
        os.chdir(cwd)
        with redirect_stdout(buffer):
            exec(compile(cells[0], "<cell>", "exec"), {"__name__": "__main__"})
    except Exception as exc:  # noqa: BLE001 - smoke test reports any failure
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        os.chdir(previous)
    first = buffer.getvalue().strip().splitlines()
    return True, first[0] if first else "(no output)"


def main() -> int:
    failures = 0
    for notebook, cwd in CASES:
        ok, detail = run_case(notebook, cwd)
        status = "OK  " if ok else "FAIL"
        rel_notebook = notebook.relative_to(ROOT)
        rel_cwd = os.path.relpath(cwd, ROOT)
        print(f"[{status}] cwd={rel_cwd:<28} {rel_notebook} -> {detail}")
        failures += 0 if ok else 1
    print(f"\n{len(CASES) - failures}/{len(CASES)} cases passed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
