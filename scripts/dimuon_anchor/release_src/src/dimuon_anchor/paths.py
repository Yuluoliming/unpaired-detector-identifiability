"""Filesystem locations used by the dimuon_anchor package.

Every path in the released code is resolved through this module, so the code can
run from a checkout without editing a single file.

Environment variables (all optional)
------------------------------------
DIMUON_ANCHOR_DATA
    Root of the downloaded open data (default: <repository>/data/zenodo).
DIMUON_ANCHOR_OUT
    Root of every generated artifact (default: <repository>/output).
DIMUON_ANCHOR_NANOAOD
    CMS Open Data NanoAOD used by the data-reduction step
    (default: <DATA>/Run2012BC_DoubleMuParked_Muons.root).
DIMUON_ANCHOR_SOURCES / DIMUON_ANCHOR_PAPER
    Only used by the paper-number audit (paper_numbers/check_paper_numbers.py):
    a tree that holds the manuscript and the regenerated result files.

Data are never written into the repository; OUT is created on demand by the
scripts that need it.
"""
from __future__ import annotations

import os
from pathlib import Path

# <repository>/src/dimuon_anchor/paths.py -> <repository>
REPO_ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("DIMUON_ANCHOR_DATA", REPO_ROOT / "data" / "zenodo"))
OUT = Path(os.environ.get("DIMUON_ANCHOR_OUT", REPO_ROOT / "output"))
MODELS = REPO_ROOT / "models"
PAPER_NUMBERS = REPO_ROOT / "paper_numbers"
NANOAOD = Path(os.environ.get("DIMUON_ANCHOR_NANOAOD",
                              DATA / "Run2012BC_DoubleMuParked_Muons.root"))

__all__ = ["REPO_ROOT", "DATA", "OUT", "MODELS", "PAPER_NUMBERS", "NANOAOD"]
