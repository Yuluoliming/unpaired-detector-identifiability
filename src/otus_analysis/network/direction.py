# -*- coding: utf-8 -*-
"""otus_analysis.network.direction -- the direction term: the stored direction of a muon follows its curvature error.

Decision of 2026-12-04 ("写进，力臂固定"); model and choices in probes/2026-12-04_network_step2_direction_term:
    phi_stored = phi_gen + f x d_phi(kernel) + q x KB x r_p x rho / pT,      KB = 0.011392 GeV/cm (3.8 T)
    r_p      the lever arm [cm], looked up in the map at the generated pT and |eta|
    f        the kernel's own direction residual shrunk to its part independent of the momentum:
             f = sigma_ind / sqrt(sigma_ind^2 + sigma_cor^2),  sigma_cor = KB r_p sigma(dpT / pT) / pT
    pair     f_pair^2 = (sigma_ind+^2 + sigma_ind-^2) / (sigma_tot+^2 + sigma_tot-^2) shrinks the kernel's opening angle:
             D' = D_gen + f_pair (D_kernel - D_gen) + rotation(mu-) - rotation(mu+)
The map: lever_arm_map.json, 8 classes of |eta| (width 0.3) x 10 bins of pT (5 to 100 GeV), written from
fd_measure_maps.npz (sha256 MAP_SHA256; fd_measure.py on open-data record 12353, 11,577,396 prompt muons).
Lookup: the muon's |eta| class, linear in ln pT between the bins' mean pT, constant outside.

Replaces nt_model.load_map / write_map's check, ni_core.load_map, fd_predict.lookup, ni_core.lookup, the split factor
of nt_model.ChainT.__init__, the angles of fd_forward.Chain3.__init__ and set_split, and nt_split_check's formula.
Not here: the chains (Chain3, ChainT) that rotate the pairs of the cache; see the package's README in the report.
"""
import math

import numpy as np

from ..taskkit.taskkit import load_json, sha256_file

KB = 0.011392                       # GeV/cm, 0.3 x 3.8 T / 100
MAP_SHA256 = "5477d7468491142b7b1ee209e991b372fdefc1897bc20e91035bc220a754da1b"   # fd_measure_maps.npz
MAP_KEYS = ("eta_edges", "pt_edges", "mean_pt", "r_p_cm", "r_p_error_cm", "sigma_rel_pt", "sigma_dphi_independent", "n")
MODES = ("all", "sim", "off", "weak", "all+E")
MAIN, CONTROL = "all", "sim"
COS_LINE = 0.9999                   # pairs with |cos D_kernel| >= this are left out of the pair statistics (nt_run, stage ka)


def load_map(path, sha256=MAP_SHA256):
    """The map from lever_arm_map.json as float64 arrays; the file must record the measured maps' sha256 (nt_model)."""
    d = load_json(path)
    if d["source"]["sha256"] != sha256:
        raise ValueError("the map records the source {}, not {}".format(d["source"]["sha256"], sha256))
    return {k: np.array(d[k], dtype=np.float64) for k in MAP_KEYS}


def load_measured_maps(path, sha256=MAP_SHA256):
    """The measured maps (fd_measure_maps.npz) after checking the file's own sha256 (nt_model.write_map's check)."""
    got = sha256_file(path)
    if got != sha256:
        raise ValueError("the measured maps are not the recorded file: {}".format(got))
    m = np.load(path)
    return {k: np.asarray(m[k], dtype=np.float64) for k in MAP_KEYS}


def lookup(maps, key, pt, aeta):
    """The map `key` at (pT, |eta|): the |eta| class, linear in ln pT between the bins' mean pT, constant outside
    (fd_predict.lookup, ni_core.lookup)."""
    ne = maps["eta_edges"].size - 1
    ie = np.clip(np.searchsorted(maps["eta_edges"], aeta, side="right") - 1, 0, ne - 1)
    x = np.log(pt)
    out = np.empty(pt.size)
    for k in range(ne):
        s = ie == k
        if not s.any():
            continue
        ok = np.isfinite(maps[key][k])
        out[s] = np.interp(x[s], np.log(maps["mean_pt"][k][ok]), maps[key][k][ok])
    return out


def lever_arm(maps, pt, aeta, factor=1.0, constant=None):
    """Lever arm r_p [cm] of each muon (fd_forward.Chain3: lookup times factor, or one constant for every muon)."""
    if constant is not None:
        return np.full(np.asarray(pt).size, float(constant))
    return lookup(maps, "r_p_cm", pt, aeta) * factor


def spreads(maps, pt, aeta, kb=KB):
    """Per muon: (sigma_ind, sigma_cor) [rad], the part of the spread of d_phi independent of the curvature error and
    the part that follows it, KB r_p sigma(dpT / pT) / pT."""
    ind = lookup(maps, "sigma_dphi_independent", pt, aeta)
    cor = kb * lookup(maps, "r_p_cm", pt, aeta) * lookup(maps, "sigma_rel_pt", pt, aeta) / pt
    return ind, cor


def shrink_factor(ind, cor):
    """f = sigma_ind / sqrt(sigma_ind^2 + sigma_cor^2) (nt_split_check's f_model)."""
    return ind / np.hypot(ind, cor)


def pair_split(maps, pt_p, aeta_p, pt_n, aeta_n, kb=KB):
    """(sigma_tot, f_pair) of each pair: the total spread of D_stored - D_gen [rad] and the factor that shrinks the
    kernel's own opening angle (nt_model.ChainT.__init__)."""
    ind = cor = 0.0
    for pt, ae in ((pt_p, aeta_p), (pt_n, aeta_n)):
        ind = ind + lookup(maps, "sigma_dphi_independent", pt, ae) ** 2
        cor = cor + (kb * lookup(maps, "r_p_cm", pt, ae) * lookup(maps, "sigma_rel_pt", pt, ae) / pt) ** 2
    return np.sqrt(ind + cor), np.sqrt(ind / (ind + cor))


def opening_angles(pg_p, pg_n, cdphi):
    """(D_gen, its sign, D_kernel): D = phi(mu-) - phi(mu+), the generated one wrapped to [-pi, pi), the kernel's from
    the cached cos of the opening angle with the generated sign (fd_forward.Chain3.__init__)."""
    d_gen = (pg_n - pg_p + math.pi) % (2.0 * math.pi) - math.pi
    sgn = np.where(d_gen >= 0, 1.0, -1.0)
    d_rec = sgn * np.arccos(np.clip(cdphi, -1.0, 1.0))
    return d_gen, sgn, d_rec


def split_angle(d_gen, d_rec, f):
    """The base angle D_gen + f (D_kernel - D_gen) (nt_model.ChainT.set_split; f a number or one per pair)."""
    return d_gen + f * (d_rec - d_gen)


def pair_statistics(w, lever_p, lever_n, f_pair, d_rec, cos_line=COS_LINE):
    """Pool statistics of nt_run, stage ka: the lever arm's w-weighted mean and 5/50/95% quantiles over both muons;
    f_pair's w-weighted mean and quantiles over the pairs with |cos D_kernel| < cos_line and w > 0."""
    lev = np.concatenate([lever_p, lever_n])
    ww = np.tile(w, 2)
    ok = (np.abs(np.cos(d_rec)) < cos_line) & (w > 0)
    f, wo = f_pair[ok], w[ok]
    return {"lever_arm_cm_weighted_mean": float((ww * lev).sum() / ww.sum()),
            "lever_arm_cm_quantiles_5_50_95": [float(v) for v in np.quantile(lev, [0.05, 0.5, 0.95])],
            "split_factor_weighted_mean": float((wo * f).sum() / wo.sum()),
            "split_factor_quantiles_5_50_95": [float(v) for v in np.quantile(f, [0.05, 0.5, 0.95])],
            "pairs_used": int(ok.sum())}


def split_check(table, kb=KB):
    """nt_split_check: per cell of fd_measure.json's table, f_direct = sigma_ind / sigma_tot, f_model (the formula)
    and the total from the quadrature over the measured total."""
    rows = []
    for c in table:
        ind, tot, pt = c["sigma68_dphi_independent_rad"], c["sigma68_dphi_rad"], c["mean_pT_GeV"]
        cor = kb * c["r_p_cm"] * c["sigma68_relative_pT"] / pt
        rows.append({"abs_eta": c["abs_eta"], "pt": c["pt"], "mean_pT_GeV": pt, "n": c["n"], "f_direct": ind / tot,
                     "f_model": ind / float(np.hypot(ind, cor)), "total_from_quadrature_over_total": float(np.hypot(ind, cor)) / tot})
    for r in rows:
        r["f_model_minus_f_direct"] = r["f_model"] - r["f_direct"]
    return rows
