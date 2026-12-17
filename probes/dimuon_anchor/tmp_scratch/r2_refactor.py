from pathlib import Path
import shutil

root = Path(".")
paths = root / "code" / "otus_core" / "paths.py"
paths.write_text('''"""Filesystem locations for the dimuon-anchor project.

ROOT is derived from this file, so the checkout can be moved or renamed without
editing code. Large derived data live under DIMUON_ANCHOR_DATA (default:
ROOT / "work"). The raw CMS NanoAOD may live outside the checkout; point
DIMUON_ANCHOR_NANOAOD at it in that case.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_DATA_ENV = os.environ.get("DIMUON_ANCHOR_DATA")
DATA = Path(_DATA_ENV) if _DATA_ENV else ROOT / "work"

_NANOAOD_ENV = os.environ.get("DIMUON_ANCHOR_NANOAOD")
NANOAOD = (
    Path(_NANOAOD_ENV)
    if _NANOAOD_ENV
    else ROOT / "data" / "Run2012BC_DoubleMuParked_Muons.root"
)


def require_nanoaod() -> Path:
    """Return the raw NanoAOD path or raise with an actionable message."""
    if NANOAOD.is_file():
        return NANOAOD
    raise FileNotFoundError(
        "Raw CMS NanoAOD not found at %s. Set DIMUON_ANCHOR_NANOAOD to the "
        "Run2012BC_DoubleMuParked_Muons.root file, or place it under data/ in "
        "the project root." % NANOAOD
    )
''', encoding="utf-8")

# qa_peaks.py
p = root / "code" / "qa_peaks.py"
shutil.copy2(p, p.with_suffix(".py.bak_release"))
t = p.read_text(encoding="utf-8")
t = t.replace('import uproot\n\nDATA = r"C:\\Users\\AhrixMarin\\Desktop\\otus_rebirth\\data\\Run2012BC_DoubleMuParked_Muons.root"\n',
              'import uproot\n\nfrom otus_core.paths import NANOAOD\n')
t = t.replace('    args = ap.parse_args()\n\n    edges =',
              '    args = ap.parse_args()\n\n    if not NANOAOD.is_file():\n        ap.error("raw NanoAOD not found at %s; set DIMUON_ANCHOR_NANOAOD" % NANOAOD)\n\n    edges =')
t = t.replace('    with uproot.open(DATA) as f:', '    with uproot.open(NANOAOD) as f:')
p.write_text(t, encoding="utf-8")

# make_pairs.py
p = root / "code" / "make_pairs.py"
shutil.copy2(p, p.with_suffix(".py.bak_release"))
t = p.read_text(encoding="utf-8")
t = t.replace('ROOT = Path(__file__).resolve().parents[1]\nSRC = ROOT / "data" / "Run2012BC_DoubleMuParked_Muons.root"\n',
              'from otus_core.paths import NANOAOD, ROOT\n\nSRC = NANOAOD\n')
t = t.replace('    args = ap.parse_args()\n\n    outdir = ROOT / args.out',
              '    args = ap.parse_args()\n\n    if not SRC.is_file():\n        raise SystemExit(\n            "Raw CMS NanoAOD file not found: %s\\n"\n            "Set DIMUON_ANCHOR_NANOAOD to the Run2012BC_DoubleMuParked_Muons.root "\n            "file, or place it under data/ in the project root." % SRC\n        )\n\n    outdir = ROOT / args.out')
t = t.replace('        "source": str(SRC),',
              '        "source": str(SRC.relative_to(ROOT)) if SRC.is_relative_to(ROOT) else SRC.name,')
p.write_text(t, encoding="utf-8")

# otus_comparison.py
p = root / "code" / "ml" / "otus_comparison.py"
shutil.copy2(p, p.with_suffix(".py.bak_release"))
t = p.read_text(encoding="utf-8")
t = t.replace('import json\nimport pathlib\n', 'import json\nimport os\nimport pathlib\n')
t = t.replace('OTUS = pathlib.Path(r"C:\\Users\\AhrixMarin\\Desktop\\otus_program\\legacy\\otus")',
              'OTUS = pathlib.Path(os.environ.get("DIMUON_ANCHOR_OTUS", str(ROOT.parent / "otus")))')
t = t.replace('Both projects learn a detector-level map from unlabelled CMS open data. They differ in',
              'Set DIMUON_ANCHOR_OTUS if the OTUS checkout is not a sibling of this project.\n\nBoth projects learn a detector-level map from unlabelled CMS open data. They differ in')
p.write_text(t, encoding="utf-8")
print("written")
