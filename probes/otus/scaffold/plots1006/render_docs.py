"""Shared renderer for the EXPLAIN documents and the explanation notebooks."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf


def build_markdown(intro: str, sections: list[tuple[str, str, list[str]]], catalogue: str,
                   notes: str, out_path: Path) -> None:
    parts = [intro]
    for png, title, bullets in sections:
        parts.append(f"\n---\n\n## {title}\n")
        parts.append(f"![{title}]({png})\n")
        parts.append("\n".join(f"- {b}" for b in bullets))
        parts.append("")
    parts.append("\n---\n\n" + catalogue)
    parts.append("\n---\n\n" + notes)
    out_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"[ok] {out_path}")


def plot_cell(script_name: str) -> str:
    """A code cell that regenerates the figures from any working directory.

    The notebooks live below the repository root (`plots1006/` and its `en/`
    subfolder) while the plotting scripts sit in `plots1006/`, so a bare
    `%run make_plots.py` fails unless the kernel's CWD happens to be that
    folder. This cell walks up from the CWD looking for the script.
    """
    return f'''import pathlib, runpy

SCRIPT = "{script_name}"
SUBDIRS = ("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus/scaffold/plots1006", "plots1006", "en", ".")
found = None
for root in [pathlib.Path.cwd(), *list(pathlib.Path.cwd().parents)[:4]]:
    for sub in SUBDIRS:
        candidate = root / sub / SCRIPT
        if candidate.is_file():
            found = candidate
            break
    if found is not None:
        break
if found is None:
    raise FileNotFoundError(
        f"could not find {{SCRIPT}} starting from {{pathlib.Path.cwd()}}"
    )
print("running", found.resolve())
runpy.run_path(str(found), run_name="__main__")
'''


def build_notebook(intro: str, sections: list[tuple[str, str, list[str]]], catalogue: str,
                   notes: str, out_path: Path, run_label: str,
                   plot_script: str) -> None:
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(intro),
        nbf.v4.new_markdown_cell(run_label),
        nbf.v4.new_code_cell(plot_cell(plot_script)),
        nbf.v4.new_markdown_cell(catalogue),
    ]
    for png, title, bullets in sections:
        cells.append(
            nbf.v4.new_markdown_cell(f"## {title}\n\n" + "\n".join(f"- {b}" for b in bullets))
        )
        cells.append(nbf.v4.new_markdown_cell(f"![{title}]({png})"))
    cells.append(nbf.v4.new_markdown_cell(notes))
    nb["cells"] = cells
    nbf.validate(nb)
    with open(out_path, "w", encoding="utf-8") as handle:
        nbf.write(nb, handle)
    print(f"[ok] {out_path}")
