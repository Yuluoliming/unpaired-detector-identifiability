# -*- coding: utf-8 -*-
"""The data-stage joint fit, version 3: version 2 with both model tables expanded at the fitted point.

Version 2 used tables expanded at theta = 0:  model(theta) = base(0) + d(0) * theta.  At the solution kappa is
0.14, 95 derivative steps from 0, and the window variance goes as (1 + kappa)^2: a kernel pass run AT the
solution gives a variance up to 3.45 data errors above the table's linear value
(probes/2026-12-03_jpsi_model_histograms, H2).  Version 3:

    model(theta) = base(theta_ref) + d(theta_ref) * (theta - theta_ref),     theta_ref = kbase2.json's theta,

tables from probes/2026-12-03_tables_at_solution (same pools, weights, cuts and seed protocol as version 2's).
The model terms of deviation D3 follow: sampling errors at theta_ref, derivative noise times (theta - theta_ref)^2.
The J/psi weight-choice term W2 - W1 stays the theta = 0 difference (jtc_w2_base.json has no other point).
Nothing else differs from fitv2, whose module is patched in place: import this module INSTEAD of fitv2, never both
ways round in one process.
"""
import json
import os

import numpy as np

import fitv2 as F

HERE = os.path.dirname(os.path.abspath(__file__))
TDIR = os.path.join(os.path.dirname(HERE), "2026-12-03_tables_at_solution")
_tab = json.load(open(os.path.join(TDIR, "jtc_table.json"), encoding="utf-8"))
THETA_REF = np.array(_tab["theta_ref"], float)
assert THETA_REF.shape == (12,)
_z = json.load(open(os.path.join(TDIR, "zt_theta0.json"), encoding="utf-8"))
assert np.allclose(np.array(_z["theta_ref"], float), THETA_REF, rtol=0, atol=1e-15), "the two tables' expansion points differ"

F.JR.TABLE = os.path.join(TDIR, "jtc_table.json")
F.MC.EXTRA = json.load(open(os.path.join(TDIR, "jtc_extras.json"), encoding="utf-8"))
F.R.ZDIR = TDIR
F.R.ZEX = json.load(open(os.path.join(TDIR, "zt_extras.json"), encoding="utf-8"))

_MM0, _MC0, _ZC0 = F.KF.model_moments, F.MC.model_cov, F.R.z_cov


def _model_moments(theta, res, base, der, S):
    return _MM0(np.asarray(theta, float) - THETA_REF, res, base, der, S)


F.KF.model_moments = _model_moments
F.MC.model_cov = lambda c, theta, parts: _MC0(c, np.asarray(theta, float) - THETA_REF, parts)
F.R.z_cov = lambda c, theta: _ZC0(c, np.asarray(theta, float) - THETA_REF)

fit, new_context, freeze, residuals, jacobian, blocks = F.fit, F.new_context, F.freeze, F.residuals, F.jacobian, F.blocks
PRIOR, NAMES, KF, KB, RES, JR, MC, R, KC, K1 = F.PRIOR, F.NAMES, F.KF, F.KB, F.RES, F.JR, F.MC, F.R, F.KC, F.K1
