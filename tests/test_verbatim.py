# -*- coding: utf-8 -*-
"""Verbatim moves: every library module that says it copies functions and constants from a probe script holds
them identical to the script's, name by name (ast.dump of the definition, so comments and blank lines do not
count), and the sha256 its docstring gives for the source is the source's sha256 today.

V1  otus_analysis/fit/core.py          <- probes/2026-11-29_fit_library/kfit.py                every name
V2  otus_analysis/background/like.py   <- probes/2026-11-29_background_layer/bg_like.py        every name
V3  otus_analysis/background/layer.py  <- bg_layer.py (SETUP, ALL_J, MRES, masks), bg_joint.py (CELLS, KEYS,
                                          _safe_chol), probes/2026-11-29_fit_library/kctrl3.py (dispersion)
V4  the sha256 written in the docstrings of core.py and like.py (raw or CRLF -> LF form) is the source's.
    M3 (2026-12-08) rewrote kfit.py's sys.path line and updated core.py's pin; V1 shows no function changed.
"""
import ast
import hashlib
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))          # the pattern of tests/test_codemap.py

from otus_analysis import paths  # noqa: E402
from otus_analysis.taskkit import lint  # noqa: E402

LIB = os.path.join(ROOT, "src", "otus_analysis")
CASES = [
    ("V1", os.path.join(LIB, "fit", "core.py"), ("fit_library", "kfit.py"), None),
    ("V2", os.path.join(LIB, "background", "like.py"), ("bg_layer", "bg_like.py"), None),
    ("V3a", os.path.join(LIB, "background", "layer.py"), ("bg_layer", "bg_layer.py"), ("SETUP", "ALL_J", "MRES", "masks")),
    ("V3b", os.path.join(LIB, "background", "layer.py"), ("bg_layer", "bg_joint.py"), ("CELLS", "KEYS", "_safe_chol")),
    ("V3c", os.path.join(LIB, "background", "layer.py"), ("fit_library", "kctrl3.py"), ("dispersion",)),
]


def _top(path):
    with open(path, encoding="utf-8") as fh:
        funcs, consts = lint._top(ast.parse(fh.read()))
    return {**consts, **funcs}


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_identical(case):
    _, mine_path, src, names = case
    mine, theirs = _top(mine_path), _top(paths.loc(*src))
    names = sorted(mine) if names is None else names
    assert names, "nothing to compare"
    missing = [n for n in names if n not in mine or n not in theirs]
    differ = [n for n in names if n in mine and n in theirs and mine[n] != theirs[n]]
    assert not missing and not differ, {"missing": missing, "differ": differ}


@pytest.mark.parametrize("mod, src", [(os.path.join(LIB, "fit", "core.py"), ("fit_library", "kfit.py")),
                                      (os.path.join(LIB, "background", "like.py"), ("bg_layer", "bg_like.py"))],
                         ids=["core", "like"])
def test_pins(mod, src):
    with open(mod, encoding="utf-8") as fh:
        doc = ast.get_docstring(ast.parse(fh.read())) or ""
    pins = set(re.findall(r"\b[0-9a-f]{64}\b", doc))
    with open(paths.loc(*src), "rb") as fh:
        raw = fh.read()
    have = {hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()}
    assert pins and pins <= have, {"docstring": sorted(pins), "source": sorted(have)}
