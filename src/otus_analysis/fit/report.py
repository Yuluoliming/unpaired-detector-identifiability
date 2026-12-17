# -*- coding: utf-8 -*-
"""otus_analysis.fit.report -- read-outs of a fitted configuration, and its comparison with a stored record.

Does: the three tiers by the ratio of the error to the prior (0.316 and 0.949, decided 2026-11-26), the correlation
of the twelve, the eigen-widths in prior units (kbase2.py, kbase4.py), and the regression of a fit against the
record a probe stored for the same configuration.
Reads: the record file given to compare().  Writes: nothing.
"""
import numpy as np

from . import core
from .model import read_json

LINE_DATA = 0.316
LINE_PRIOR = 0.949


def tier(rho):
    return "data" if rho <= LINE_DATA else ("prior" if rho >= LINE_PRIOR else "partial")


def summary(out):
    """rho = sigma / prior, tiers, the largest correlation and the eigen-widths of the twelve (prior units)."""
    P = np.asarray(core.PRIOR, float)
    sg = np.asarray(out["sigma"], float)[:12]
    Ct = np.asarray(out["cov"], float)[:12, :12]
    corr = Ct / np.outer(sg, sg)
    off = np.abs(corr - np.eye(12))
    i, j = np.unravel_index(np.argmax(off), off.shape)
    width = np.sqrt(np.maximum(np.linalg.eigvalsh(Ct / np.outer(P, P)), 0.0))
    rho = sg / P
    return {"names": list(core.NAMES), "theta": np.asarray(out["theta"], float).tolist(), "sigma": sg.tolist(),
            "rho": rho.tolist(), "tier": [tier(v) for v in rho],
            "largest_correlation": [core.NAMES[i], core.NAMES[j], float(corr[i, j])],
            "eigen_width_prior_units": width.tolist(), "n_directions_fixed_by_data": int((width <= LINE_DATA).sum()),
            "chi2": float(out["chi2"]), "ndf": int(out["ndf"]), "freeze_cycles": int(out["freeze_cycles"]),
            "iters": [int(v) for v in out["iters"]]}


def compare(out, record_path, chi2_key="chi2"):
    """The fit against the stored record: chi2, theta in the record's errors, the errors relative, the iterations."""
    rec = read_json(record_path)
    sig = np.asarray(rec["sigma"], float)[:12]
    th = np.asarray(out["theta"], float)
    d_theta = np.abs(th - np.asarray(rec["theta"], float)) / sig
    d_sigma = np.abs(np.asarray(out["sigma"], float)[:12] / sig - 1.0)
    par, rpar = np.asarray(out["par"], float), np.asarray(rec["par"], float)
    d_par = np.abs(par - rpar) / np.maximum(np.abs(rpar), 1e-12)
    rec_iters = rec.get("iters")
    return {"chi2": float(out["chi2"]), "chi2_record": float(rec[chi2_key]),
            "d_chi2": float(out["chi2"] - rec[chi2_key]),
            "max_dtheta_over_sigma": float(d_theta.max()), "max_dsigma_rel": float(d_sigma.max()),
            "max_dpar_rel": float(d_par.max()),
            "iters": [int(v) for v in out["iters"]], "iters_record": rec_iters,
            "iters_equal": bool(rec_iters is None or [int(v) for v in rec_iters] == [int(v) for v in out["iters"]]),
            "freeze_cycles": int(out["freeze_cycles"]), "freeze_cycles_record": rec.get("freeze_cycles"),
            "cycles_equal": bool(rec.get("freeze_cycles") is None
                                 or int(rec["freeze_cycles"]) == int(out["freeze_cycles"]))}
