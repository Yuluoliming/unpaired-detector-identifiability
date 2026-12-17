# -*- coding: utf-8 -*-
"""Known answers of otus_analysis.fit against the records of the probes it replaces (CPU, about a minute).

F1  presets(): every anchor is a preset; every input file of every preset exists; every record exists.
F2  kbase and kbase1 (one freeze, two passes; probes/2026-11-29_fit_library/kbase.json, kbase1.json): with the
    whiteners frozen at the start, the residuals at the stored pass-one solution give the stored chi2_pass1;
    with the control denominators frozen there, the residuals at the stored solution give chi2_pass2.  Exact up to
    the order of floating-point sums: relative 1e-9.
F3  kbase2, kbase3 and every kbase4*: frozen at the stored solution, the residual vector has the record's number
    of rows (ndf + number of parameters) and is finite.  The full refits of all anchors are the smoke's
    (probes/2026-12-08_refactor), not a test: they take minutes each.
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from otus_analysis.fit import ANCHORS, JointFit, presets  # noqa: E402
from otus_analysis.fit.model import read_json  # noqa: E402

PRESETS = presets()


def test_presets_and_inputs():
    assert set(ANCHORS) <= set(PRESETS), sorted(set(ANCHORS) - set(PRESETS))
    missing = {name: [role for role, p in cfg.files().items() if not os.path.isfile(p)]
               for name, cfg in PRESETS.items()}
    missing = {k: v for k, v in missing.items() if v}
    assert not missing, missing


@pytest.mark.parametrize("name", ["kbase", "kbase1"])
def test_two_pass_components(name):
    cfg = PRESETS[name]
    rec = read_json(cfg.record)
    jf = JointFit(cfg)
    jf.freeze(jf.start())
    jf.sd = None
    r1 = jf.residuals(np.asarray(rec["par_pass1"], float))
    jf.sd = jf.denominators(np.asarray(rec["par_pass1"], float))
    r2 = jf.residuals(np.asarray(rec["par"], float))
    assert float(r1 @ r1) == pytest.approx(rec["chi2_pass1"], rel=1e-9, abs=0)
    assert float(r2 @ r2) == pytest.approx(rec["chi2_pass2"], rel=1e-9, abs=0)


@pytest.mark.parametrize("name", [n for n in ANCHORS if n not in ("kbase", "kbase1")])
def test_rows_at_the_stored_solution(name):
    cfg = PRESETS[name]
    rec = read_json(cfg.record)
    par = np.asarray(rec["par"], float)
    jf = JointFit(cfg)
    jf.freeze(par)
    jf.sd = jf.denominators(par)
    r = jf.residuals(par)
    assert np.all(np.isfinite(r))
    assert r.size == int(rec["ndf"]) + par.size
