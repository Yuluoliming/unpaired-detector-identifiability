# -*- coding: utf-8 -*-
"""otus_analysis.fit -- the data-stage joint fit of the twelve parameters (Z + J/psi), one object per configuration.

    config    FitConfig, presets() (the stored baselines kbase, kbase1, kbase2, kbase3 and every kbase4_*), ANCHORS
    core      constants and the pure functions moved verbatim from probes/2026-11-29_fit_library/kfit.py
    model     tables, the model's window numbers, the model's own errors
    joint     JointFit: residuals, Jacobian, freeze, two passes, Gauss-Newton or the damped solver, the freeze cycle
    report    tiers, correlations, eigen-widths, and the regression against a stored record

    from otus_analysis.fit import presets, JointFit
    cfg = presets()["kbase4_Vzh_zc"]
    out = JointFit(cfg).fit()          # starts where the stored fit started
"""
from .config import ANCHORS, FitConfig, from_stored, presets  # noqa: F401
from .joint import JointFit  # noqa: F401
