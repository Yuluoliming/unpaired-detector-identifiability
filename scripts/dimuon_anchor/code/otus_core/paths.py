"""Filesystem locations for the dimuon-anchor project.

ROOT is derived from this file, so the checkout can be moved or renamed without
editing code. Large derived data live under DIMUON_ANCHOR_DATA (default since M4, 2026-12-08:
D:/otus_program_data/dimuon_anchor, which holds datasets/, zpriors/, hists/, sim/, data/). The raw CMS NanoAOD may live outside the checkout; point
DIMUON_ANCHOR_NANOAOD at it in that case.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

_DATA_ENV = os.environ.get("DIMUON_ANCHOR_DATA")
DATA = Path(_DATA_ENV) if _DATA_ENV else Path(r"D:\otus_program_data\dimuon_anchor")

_NANOAOD_ENV = os.environ.get("DIMUON_ANCHOR_NANOAOD")
NANOAOD = (
    Path(_NANOAOD_ENV)
    if _NANOAOD_ENV
    else Path(r"D:\otus_program_data\dimuon_anchor\data") / "Run2012BC_DoubleMuParked_Muons.root"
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
