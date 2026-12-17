# -*- coding: utf-8 -*-
"""otus_analysis.fit.model -- the model side of the data-stage fit: tables, the window numbers, their own errors.

Does: loads the two linear tables (base numbers and twelve derivatives per cell), evaluates the model's four
window numbers at a theta with every option of the probes written as an argument, and builds the model's own
4 x 4 uncertainty of each cell's window numbers (deviation D3).  The order of operations is the order in which
the probes' wrappers were stacked, outermost first:
    hold_cs      c, s put back to the expansion point            (fitv4.hold_cs; kbase4.hold_cs)
    quadratic    plus G.v + v.H.v/2 in v = (c_g0, s_g0, c_g1, s_g1)  (fitv4.install_quadratic)
    theta_ref    the table is used at theta - theta_ref           (fitv3._model_moments; zero before version 3)
    linear       core.model_moments                               (kfit.model_moments)
and for the model's own errors (modelcov.model_cov, rebuild2.z_cov behind the same three wrappers):
    hold_cs, then "without the four" when the quadratic form is on, then theta - theta_ref.
Reads: the table files named by a FitConfig.  Writes: nothing.
"""
import json

import numpy as np

from . import core

FOUR = [2, 3, 8, 9]
QTY = ("mean", "var", "charge")
QS = ("fw", "mean", "var", "charge")


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def table(t0, d, res):
    """(base, der, S) of one resonance from a table's base block and its derivative block."""
    base, der, S = {}, {}, {}
    for c in core.CELLS[res]:
        b = t0[str(c)]
        base[c] = {"n": b["n"], "fw": b["fw"], "mean": b["mean"], "var": b["var"], "charge": b["charge"]}
        S[c] = b["n"] / b["fw"]
        der[c] = {k: d[str(k)][str(c)] for k in range(12)}
    return base, der, S


def load_tables(z_table, j_table):
    """{res: (base, der, S)}.  Z: (moments json with cells.Z.moments, derivatives json with res.Z.d);
    J/psi: one json with "theta0" and "d" (kfit.model and rebuild2.model)."""
    z0 = read_json(z_table[0])["cells"]["Z"]["moments"]
    zd = read_json(z_table[1])["res"]["Z"]["d"]
    blob = read_json(j_table)
    return {"Z": table(z0, zd, "Z"), "J": table(blob["theta0"], blob["d"], "J")}


def expansion_point(kind, z_table, j_table):
    """theta_ref: zeros, or the tables' own point (both tables must have the same, to 1e-15)."""
    if kind == "zero":
        return np.zeros(12)
    refs = [np.array(read_json(j_table)["theta_ref"], float), np.array(read_json(z_table[0])["theta_ref"], float)]
    if not np.allclose(refs[0], refs[1], rtol=0, atol=1e-15):
        raise ValueError("the two tables' expansion points differ")
    return refs[0]


def load_quadratic(path, theta_ref):
    """(index, H, G) of the quadratic form; H[res][cell][q] and G = g_stencil - d_table (fitv4.install_quadratic)."""
    Q = read_json(path)
    idx = list(Q["index"])
    if not np.allclose(np.array(Q["theta_ref"], float), theta_ref, rtol=0, atol=1e-15):
        raise ValueError("the form belongs to another expansion point")
    if not all(theta_ref[k] == 0.0 for k in idx):
        raise ValueError("the tables must be expanded at c = s = 0")
    H = {res: {int(c): {q: np.array(row[q]["H"], float) for q in QS} for c, row in Q[res].items()}
         for res in ("Z", "J")}
    G = {res: {int(c): {q: np.array(row[q]["g_stencil"], float) - np.array(row[q]["d_table"], float) for q in QS}
               for c, row in Q[res].items()} for res in ("Z", "J")}
    return idx, H, G


def cov_j(c, theta, parts, extra, w1, w2):
    """The J/psi model's own 4 x 4 error of cell c (count, mean, variance, charge); parts among 'sampling',
    'derivative', 'weight' (modelcov.model_cov with its module globals EXTRA, W1, W2 as arguments)."""
    M = np.zeros((4, 4))
    s = extra["cells"][str(c)]
    if "sampling" in parts:
        M[1, 1] += (s["err_mean_MeV"] * 1e-3) ** 2
        M[2, 2] += s["err_var"] ** 2
        M[3, 3] += s["err_charge"] ** 2
    if "derivative" in parts:
        for j, q in enumerate(QTY):
            v = 0.0
            for k, nm in enumerate(core.NAMES):
                e = extra["even_odd"][nm][q][str(c)]
                v += theta[k] ** 2 * (0.5 * (e["even"] - e["odd"])) ** 2
            M[j + 1, j + 1] += v
    if "weight" in parts:
        dl = np.array([0.0] + [w2[str(c)][q] - w1[str(c)][q] for q in QTY])
        M += np.outer(dl, dl)
    return M


def cov_z(c, theta, extra):
    """The Z model's own 4 x 4 error of cell c: sampling and derivative noise (rebuild2.z_cov; note that it adds
    each derivative term straight into M, where cov_j sums a cell's terms first: the two are kept as they were)."""
    M = np.zeros((4, 4))
    s = extra["cells"][str(c)]
    M[1, 1] += (s["err_mean_MeV"] * 1e-3) ** 2
    M[2, 2] += s["err_var"] ** 2
    M[3, 3] += s["err_charge"] ** 2
    for j, q in enumerate(QTY):
        for k, nm in enumerate(core.NAMES):
            e = extra["even_odd"][nm][q][str(c)]
            M[j + 1, j + 1] += theta[k] ** 2 * (0.5 * (e["even"] - e["odd"])) ** 2
    return M


class Model(object):
    """The model of one configuration: tables, expansion point, optional quadratic form, optional hold of c, s,
    and the inputs of the model's own errors.  No state changes after construction."""

    def __init__(self, cfg):
        self.tables = load_tables(cfg.z_table, cfg.j_table)
        self.theta_ref = expansion_point(cfg.theta_ref, cfg.z_table, cfg.j_table)
        self.quad = load_quadratic(cfg.quadratic, self.theta_ref) if cfg.quadratic else None
        self.hold = bool(cfg.hold_cs)
        self.terms = {"J": tuple(cfg.terms_j), "Z": bool(cfg.terms_z)}
        self.extra = {"J": read_json(cfg.j_extras) if cfg.j_extras else None,
                      "Z": read_json(cfg.z_extras) if cfg.z_extras else None}
        self.w1 = read_json(cfg.w1)["theta0"] if cfg.w1 else None
        self.w2 = read_json(cfg.w2)["theta0"] if cfg.w2 else None

    def held(self, theta):
        if not self.hold:
            return theta
        t = np.array(theta, float).copy()
        t[FOUR] = self.theta_ref[FOUR]
        return t

    def moments(self, theta, res):
        """(fw, mean, var, charge, relative yields) per cell, as the stacked wrappers of the probes gave them."""
        t = self.held(theta)
        base, der, S = self.tables[res]
        fw, mean, var, chg, m = core.model_moments(np.asarray(t, float) - self.theta_ref, res, base, der, S)
        if self.quad is not None:
            idx, H, G = self.quad
            v = np.asarray(t, float)[idx]
            for c in core.CELLS[res]:
                h, g = H[res][c], G[res][c]
                fw[c] = fw[c] + float(g["fw"] @ v) + 0.5 * float(v @ h["fw"] @ v)
                mean[c] = mean[c] + float(g["mean"] @ v) + 0.5 * float(v @ h["mean"] @ v)
                var[c] = var[c] + float(g["var"] @ v) + 0.5 * float(v @ h["var"] @ v)
                chg[c] = chg[c] + float(g["charge"] @ v) + 0.5 * float(v @ h["charge"] @ v)
        return fw, mean, var, chg, m

    def cov_theta(self, theta):
        """The theta at which the model's own errors are evaluated (relative to the expansion point)."""
        t = self.held(theta)
        if self.quad is not None:
            t = np.array(t, float).copy()
            t[self.quad[0]] = self.theta_ref[self.quad[0]]
        return np.asarray(t, float) - self.theta_ref

    def own_cov(self, theta, res):
        """[4 x 4 per cell] of the model's own errors at theta, or None when this configuration has none."""
        if res == "J" and self.terms["J"]:
            t = self.cov_theta(theta)
            return [cov_j(c, t, self.terms["J"], self.extra["J"], self.w1, self.w2) for c in core.CELLS["J"]]
        if res == "Z" and self.terms["Z"]:
            t = self.cov_theta(theta)
            return [cov_z(c, t, self.extra["Z"]) for c in core.CELLS["Z"]]
        return None
