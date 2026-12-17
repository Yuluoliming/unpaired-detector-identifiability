"""fig1_common.py -- shared style, palette, saving and provenance for FIG1 progress figures.

Task: docs/figures/progress_2026-11-07/ + docs/tables/progress_2026-11-07/.
Rules honoured here: no network, no model runs, read-only inputs, every artefact
carries (source file, field path, script, repo commit).

Usage pattern (one script per chapter, e.g. code/fig1_ch3.py):

    import fig1_common as f1

    f1.begin("3_02", kind="fig", title_zh="...", ppt="第3章 ...",
             note="...", status_label="")
    f1.src("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_matrix.json", "results.B0phi.val.C2")
    fig, ax = f1.figure("full")
    ...
    f1.save(fig, "3_02_phi_structure_by_baseline")

    f1.begin("3_04", kind="tab", title_zh="...", ...)
    f1.save_table("3_04_baseline_val_metrics", headers, rows)

Rerunning a script replaces that id's ledger entry (no duplicates).
"""

from __future__ import annotations

import io
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------- paths

CODE_DIR = Path(__file__).resolve().parent
ROOT = CODE_DIR.parent
FIG_DIR = ROOT / "docs" / "figures" / "progress_2026-11-07"
TAB_DIR = ROOT / "docs" / "tables" / "progress_2026-11-07"
_SCRIPT_STEM = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else "fig1"


def _ledger_path() -> Path:
    """One ledger fragment per chapter script -- avoids write races between
    concurrently running chapter scripts (merged later by fig1_index.py)."""
    return FIG_DIR / ("_sources_%s.json" % _SCRIPT_STEM)
STATUS_PATH = ROOT / "docs" / "FIG1_STATUS.md"

for _d in (FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

REPO = ROOT / "repo"


def repo_commit() -> str:
    """Short HEAD of repo/ (the only git repo in this workspace)."""
    head = REPO / ".git" / "HEAD"
    try:
        txt = head.read_text(encoding="utf-8").strip()
        if txt.startswith("ref:"):
            ref = REPO / ".git" / txt.split(":", 1)[1].strip()
            return ref.read_text(encoding="utf-8").strip()[:7]
        return txt[:7]
    except Exception:
        return "unknown"


COMMIT = repo_commit()

# ---------------------------------------------------------------- palette
# Fixed baseline order, used identically in every figure of this task.
BASELINES = ["B0", "B0phi", "B0e", "B5"]
COLORS = {
    "B0": "#1f77b4",      # blue
    "B0phi": "#ff7f0e",   # orange
    "B0e": "#2ca02c",     # green
    "B5": "#d62728",      # red
    "truth": "#000000",   # black
    "data": "#000000",
    "sim": "#1f77b4",
    "nofsr": "#9467bd",
    "fsr": "#8c564b",
    "ref": "#7f7f7f",
    "muted": "#bbbbbb",
    "nominal": "#1f77b4",
    "variation": "#d62728",
}
# qualitative cycle for non-baseline categorical series
CYCLE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b",
         "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]
MARKERS = ["o", "s", "^", "v", "D", "P", "X", "*"]
DIVERGING = "RdBu_r"          # zero-centred quantities
SEQUENTIAL = "viridis"

BASELINE_LABELS = {"B0": r"B0", "B0phi": r"B0$\phi$", "B0e": r"B0e", "B5": r"B5"}

# ---------------------------------------------------------------- style


def style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.5,
        "axes.labelsize": 12.5,
        "axes.titlesize": 12.5,
        "legend.fontsize": 10.5,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 4.5,
        "ytick.major.size": 4.5,
        "xtick.minor.size": 2.5,
        "ytick.minor.size": 2.5,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "legend.frameon": False,
        "axes.grid": False,
        "figure.autolayout": False,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": None,     # keep the exact page size (10x5.6 / 5x4.2 in)
        "savefig.pad_inches": 0.0,
        "figure.constrained_layout.use": True,
        "errorbar.capsize": 2.0,
    })


style()

SIZES = {"full": (10.0, 5.6), "half": (5.0, 4.2)}


def limit_threads(n: int = 2) -> None:
    """Keep this task single-process and CPU-light while T7b training runs (R4)."""
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    os.environ.setdefault("MKL_NUM_THREADS", str(n))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(n))
    os.environ.setdefault("NUMEXPR_NUM_THREADS", str(n))


def figure(size: str = "full", nrows: int = 1, ncols: int = 1, **kw):
    """Create a figure at the task's exact page size ('full' 10x5.6 / 'half' 5x4.2)."""
    w, h = SIZES[size]
    grid = kw.pop("gridspec_kw", None)
    fig, axes = plt.subplots(nrows, ncols, figsize=(w, h),
                             constrained_layout=True, gridspec_kw=grid, **kw)
    fig.set_size_inches(*SIZES[size])
    return fig, axes


def panel_label(ax, text: str, x: float = -0.13, y: float = 1.04):
    ax.text(x, y, text, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="left")


def diverging_cmap():
    return plt.get_cmap(DIVERGING)


def legend(ax, *args, **kw):
    kw.setdefault("fontsize", 10.5)
    return ax.legend(*args, **kw)


def baseline_style(name: str):
    """Return (color, linestyle) for a baseline name; identity is fixed."""
    return COLORS.get(name, "k"), "-"


# ---------------------------------------------------------------- provenance / ledger

_LEDGER = {}


def _load_ledger() -> dict:
    global _LEDGER
    if _LEDGER:
        return _LEDGER
    lp = _ledger_path()
    if lp.exists():
        try:
            _LEDGER = json.loads(lp.read_text(encoding="utf-8"))
        except Exception:
            _LEDGER = {}
    _LEDGER.setdefault("_meta", {"commit": COMMIT, "created": "2026-11-07"})
    _LEDGER.setdefault("items", {})
    return _LEDGER


def _flush() -> None:
    led = _load_ledger()
    led["_meta"]["commit"] = COMMIT
    led["_meta"]["script"] = _SCRIPT_STEM
    _ledger_path().write_text(json.dumps(led, indent=1, ensure_ascii=False),
                              encoding="utf-8")


_CUR = {}

# Z anchor cells usable under the T8a-r2 fallback rule (set6): ieta*5+ipt for
# e0_p4, e1_p3, e1_p4, e2_p3, e2_p4, e3_p4.  e0_p3 is dropped (line shape
# truncated by the pbar_T cell edge), e3_p3 has no Z peak (T8a-r V3).
Z_USABLE_CELLS = [4, 8, 9, 13, 14, 19]
Z_CELL_LABEL = {4: "e0_p4", 8: "e1_p3", 9: "e1_p4", 13: "e2_p3",
                14: "e2_p4", 19: "e3_p4"}


def begin(item_id: str, kind: str = "fig", title_zh: str = "", ppt: str = "",
          note: str = "", status_label: str = "", extra: str = "",
          revision: str = "") -> dict:
    """Register metadata for one item before drawing it.

    revision -- non-empty only for the FIG1-r pass: the previous PNG/PDF (or
    CSV/MD) is renamed to <stem>_v1.<ext> on the first save of this run (R8) and
    the text is written into the ledger, so the indexes can state what changed
    and why.
    """
    _CUR.clear()
    _CUR.update(dict(id=item_id, kind=kind, title_zh=title_zh, ppt=ppt,
                     note=note, status_label=status_label, extra=extra,
                     sources=[], script=Path(sys.argv[0]).name,
                     files=[], status="done"))
    if revision:
        _CUR["revision"] = revision
    return _CUR


def _archive_old(stem: str, exts) -> list:
    """R8: keep the pre-revision artefact as <stem>_v1.<ext> (idempotent)."""
    kept = []
    for ext in exts:
        old = (FIG_DIR if ext in (".png", ".pdf") else TAB_DIR) / (stem + ext)
        bak = old.with_name(stem + "_v1" + ext)
        if bak.exists():
            # already archived by an earlier run of this revision pass (idempotent)
            kept.append(str(bak.relative_to(ROOT)).replace("\\", "/"))
        elif old.exists():
            old.rename(bak)
            kept.append(str(bak.relative_to(ROOT)).replace("\\", "/"))
    return kept


def src(path, field: str = "", note: str = "") -> None:
    """Record a provenance source (workspace-relative path + field path/array name)."""
    if not _CUR:
        raise RuntimeError("call begin() before src()")
    p = Path(str(path))
    try:
        rel = str(p.resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        rel = str(path).replace("\\", "/")
    _CUR["sources"].append(dict(file=rel, field=field, note=note))


def extra(text: str) -> None:
    """Append free-form provenance notes (e.g. selection definitions)."""
    _CUR["extra"] = (str(_CUR.get("extra", "")) + " " + text).strip()


def _commit_item(files) -> None:
    led = _load_ledger()
    rec = dict(_CUR)
    rec["files"] = list(files)
    rec["commit"] = COMMIT
    led["items"][rec["id"]] = rec
    _flush()


def save(fig, name: str, size: str = ""):
    """Save PNG (300 dpi) + PDF (vector) under FIG_DIR; record in ledger."""
    if not _CUR:
        raise RuntimeError("call begin() before save()")
    stem = name[:-4] if name.endswith(".png") else name
    png = FIG_DIR / (stem + ".png")
    pdf = FIG_DIR / (stem + ".pdf")
    if _CUR.get("revision"):
        prev = _archive_old(stem, (".png", ".pdf"))
        if prev:
            _CUR["previous"] = prev
    fig.savefig(png, dpi=300, facecolor="white")
    fig.savefig(pdf, facecolor="white")
    plt.close(fig)
    _CUR.setdefault("size", size or "")
    _commit_item([str(png.relative_to(ROOT)).replace("\\", "/"),
                  str(pdf.relative_to(ROOT)).replace("\\", "/")])
    print("  fig  -> %s (.png/.pdf)" % stem)


def save_table(name: str, headers, rows, fmt=None, align=None, caption=""):
    """Save CSV + Markdown table under TAB_DIR; record in ledger."""
    if not _CUR:
        raise RuntimeError("call begin() before save_table()")
    stem = str(name)
    for ext in (".csv", ".md"):
        if stem.endswith(ext):
            stem = stem[: -len(ext)]
    rows = [list(r) for r in rows]
    csv_path = TAB_DIR / (stem + ".csv")
    md_path = TAB_DIR / (stem + ".md")
    if _CUR.get("revision"):
        prev = _archive_old(stem, (".csv", ".md"))
        if prev:
            _CUR["previous"] = prev

    def _cell(v):
        if isinstance(v, float):
            if v != v:  # NaN
                return "—"
            return repr(round(v, 10))
        if isinstance(v, (np.floating,)):
            v = float(v)
            if v != v:
                return "—"
            return repr(round(v, 10))
        if isinstance(v, (np.integer,)):
            return str(int(v))
        return "" if v is None else str(v)

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join('"' + str(h).replace('"', '""') + '"' for h in headers) + "\n")
        for r in rows:
            fh.write(",".join('"' + _cell(v).replace('"', '""') + '"' for v in r) + "\n")

    lines = []
    if caption:
        lines.append("**%s**" % caption)
        lines.append("")
    def _md(v):
        # a literal pipe inside a cell would split the Markdown row
        return _cell(v).replace("|", "\\|").replace("\n", " ")

    lines.append("| " + " | ".join(_md(h) for h in headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(_md(v) for v in r) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _commit_item([str(csv_path.relative_to(ROOT)).replace("\\", "/"),
                  str(md_path.relative_to(ROOT)).replace("\\", "/")])
    print("  tab  -> %s (.csv/.md)" % stem)


def skip(item_id: str, reason: str, title_zh: str = "", ppt: str = "", kind: str = "fig"):
    """Record an item as skipped with an explicit reason (no fabrication)."""
    begin(item_id, kind=kind, title_zh=title_zh, ppt=ppt, note=reason)
    _CUR["status"] = "skipped"
    _CUR["skip_reason"] = reason
    _commit_item([])
    print("  skip -> %s : %s" % (item_id, reason))


def fail(item_id: str, err: BaseException, title_zh: str = "", ppt: str = "", kind: str = "fig"):
    begin(item_id, kind=kind, title_zh=title_zh, ppt=ppt)
    _CUR["status"] = "failed"
    _CUR["error"] = "%s: %s" % (type(err).__name__, err)
    _CUR["trace"] = traceback.format_exc()[-1500:]
    _commit_item([])
    print("  FAIL -> %s : %s" % (item_id, err))


def guard(item_id: str, fn, title_zh: str = "", ppt: str = "", kind: str = "fig"):
    """Run one item builder, recording failure instead of aborting the chapter."""
    try:
        return fn()
    except FileNotFoundError as e:
        fail(item_id, e, title_zh=title_zh, ppt=ppt, kind=kind)
    except Exception as e:  # noqa: BLE001
        fail(item_id, e, title_zh=title_zh, ppt=ppt, kind=kind)
    return None


# ---------------------------------------------------------------- io helpers


def load_json(relpath: str, field: str = ""):
    """Load a JSON input and register its provenance automatically."""
    path = ROOT / relpath
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    src(relpath, field)
    return data


def load_npz(relpath: str, field: str = ""):
    path = ROOT / relpath
    data = np.load(path, allow_pickle=True)
    src(relpath, field)
    return data


def r2(val, nd: int = 3):
    """Round for display, keeping None/NaN visible as '--'."""
    try:
        if val is None:
            return "--"
        f = float(val)
        if f != f:
            return "--"
        return ("%." + str(nd) + "g") % f
    except Exception:
        return str(val)


def pct(val, nd: int = 2):
    try:
        return ("%." + str(nd) + "f") % (100.0 * float(val))
    except Exception:
        return "--"


def save_chain(data_dict, name: str) -> None:
    """Small helper: dump arrays used by a figure (audit trail next to the ledger)."""
    if not _CUR:
        return
    d = FIG_DIR / "_arrays"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / (name + ".npz"), **data_dict)


if __name__ == "__main__":
    print("ROOT      =", ROOT)
    print("FIG_DIR   =", FIG_DIR)
    print("TAB_DIR   =", TAB_DIR)
    print("COMMIT    =", COMMIT)
    print("matplotlib=", matplotlib.__version__, " numpy=", np.__version__)
    fig, ax = figure("half")
    ax.set_xlabel(r"$p_T$ [GeV]")
    ax.set_ylabel("entries")
    ax.plot([0, 1, 2], [0, 1, 4], "k-")
    ax.legend([r"$B0$"], loc="upper left")
    begin("0_99_smoke", kind="fig", title_zh="smoke", ppt="-", note="smoke test")
    save(fig, "0_99_smoke_test")
    begin("0_98_smoke", kind="tab", title_zh="smoke", ppt="-", note="smoke test")
    save_table("0_98_smoke_table", ["a", "b"], [[1, 2.5], ["x", 3]])
    print("OK")
