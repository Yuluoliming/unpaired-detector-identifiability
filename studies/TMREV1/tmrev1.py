"""TMREV1: model-side template chain for four resonance lines.

Independent implementation from SPEC.md (payload/SPEC.md).  numpy only, CPU.
"""
import json
import os

import numpy as np

PI = np.pi
FORTY8_OVER_4P8 = 48 / 4.8
NIN96_OVER_2PI = 96 / (2.0 * PI)
TWO_PI = 2.0 * PI

NB_ROWS = 12
NB_PAIRPT = 14


# ----------------------------------------------------------------------------- tables
def load_tables(line_dir):
    t = np.load(os.path.join(line_dir, "tables.npz"))
    tab = {k: t[k] for k in t.files}
    tab["cells"] = np.asarray(tab["cells"], dtype=np.int64)
    return tab


def cell_lut(cells, size=64):
    lut = np.full(size, -1, dtype=np.int64)
    for r, c in enumerate(cells):
        ci = int(c)
        if 0 <= ci < size:
            lut[ci] = r
    return lut


# ----------------------------------------------------------------------------- lookups
def lever_look(key, gpt, aeta, tab):
    """linear interpolation of lever_<key>[k] on ln(gpt), k = |eta| class"""
    k = np.clip(np.searchsorted(tab["lever_eta_edges"], aeta, side="right") - 1, 0, 7)
    out = np.empty(gpt.shape, dtype=np.float64)
    lg = np.log(gpt)
    for kk in range(8):
        m = k == kk
        if not m.any():
            continue
        out[m] = np.interp(lg[m], np.log(tab["lever_mean_pt"][kk]),
                           tab["lever_" + key][kk])
    return out


# ----------------------------------------------------------------------------- one part
def compute_part(line_dir, part_file, tab, opts=None):
    """Return dict of histograms and counts for one part.

    opts: dict with keys
      zero_fields   : bool  - set all fields to 0 (C2)
      no_direction  : bool  - cosd = cdphi (C2)
      pass_ones     : bool  - pass_table replaced by ones (C4)
      swap          : bool  - exchange the two halves of muon arrays (C3)
      collect       : bool  - also return per-pair arrays (for C6/C7)
      checks        : bool  - run the per-part C1/C7 diagnostics
    """
    o = dict(zero_fields=False, no_direction=False, pass_ones=False,
             swap=False, collect=False, checks=False, collect_var="B")
    if opts:
        o.update(opts)

    d = np.load(os.path.join(line_dir, part_file))
    nbins = tab["mass_edges"].shape[0] - 1
    n = d["cdphi"].shape[0]
    n2 = 2 * n

    # ---- convention 1: float32 -> float64 first
    mu = {}
    for key in ("q", "pt", "gpt", "eta", "phi", "r", "center", "eta_r"):
        a = d[key]
        mu[key] = a.astype(np.float64) if a.dtype != np.float64 else np.array(a, dtype=np.float64)

    pair = {"cdphi": np.array(d["cdphi"], dtype=np.float64),
            "pos1": np.array(d["pos1"], dtype=bool),
            "w": np.array(d["w"], dtype=np.float64)}

    diag = {}
    if o["checks"]:
        q = mu["q"]
        diag["q_prod_ok"] = bool(np.all(q[:n] * q[n:] == -1))
        n_q_bad = int(np.count_nonzero(q[:n] * q[n:] != -1))
        diag["q_prod_nbad"] = n_q_bad
        diag["pos1_ok"] = bool(np.all(pair["pos1"] == (q[:n] > 0)))
        diag["pos1_nbad"] = int(np.count_nonzero(pair["pos1"] != (q[:n] > 0)))
        diag["gpt_eq_pt"] = bool(np.all(mu["gpt"] == mu["pt"]))
        diag["gpt_pt_maxabsdiff"] = float(np.max(np.abs(mu["gpt"] - mu["pt"])))
        rr = mu["r"]
        diag["r_ge_m2"] = bool(np.all(rr >= -2.0))
        diag["n_r_exact_m2"] = int(np.count_nonzero(rr == -2.0))
        diag["n_mu"] = int(n2)
        diag["n_pairs"] = int(n)
        diag["gpt_min"] = float(np.min(mu["gpt"]))

    if o["swap"]:
        for key in mu:
            a = mu[key]
            mu[key] = np.concatenate([a[n:], a[:n]])
        pair["pos1"] = (mu["q"][:n] > 0)

    # ---- split halves into positive muon (p) / negative muon (n)
    pos1 = pair["pos1"]
    def halves(key, src=None):
        a = mu[key] if src is None else src
        return (np.where(pos1, a[:n], a[n:]), np.where(pos1, a[n:], a[:n]))

    pt_p, pt_n = halves("pt")
    gpt_p, gpt_n = halves("gpt")
    eta_p, eta_n = halves("eta")
    phi_p, phi_n = halves("phi")
    r_p, r_n = halves("r")
    cen_p, cen_n = halves("center")
    etar_p, etar_n = halves("eta_r")

    # ---- 3.1 corrected?
    group_edges = tab["group_edges"]
    aeta_p = np.abs(eta_p)
    aeta_n = np.abs(eta_n)
    grp_p = np.searchsorted(group_edges, aeta_p, side="right")
    grp_n = np.searchsorted(group_edges, aeta_n, side="right")
    corr_p = grp_p < 4
    corr_n = grp_n < 4

    # ---- 3.2 field lookup
    if o["zero_fields"]:
        x = np.zeros(9312, dtype=np.float64)
    else:
        x = tab["fields"]
    row_p = np.clip(np.trunc((eta_p + 2.4) * FORTY8_OVER_4P8).astype(np.int64), 0, 47)
    col_p = np.clip(np.trunc((phi_p + PI) * NIN96_OVER_2PI).astype(np.int64), 0, 95)
    row_n = np.clip(np.trunc((eta_n + 2.4) * FORTY8_OVER_4P8).astype(np.int64), 0, 47)
    col_n = np.clip(np.trunc((phi_n + PI) * NIN96_OVER_2PI).astype(np.int64), 0, 95)
    cell_p = row_p * 96 + col_p
    cell_n = row_n * 96 + col_n
    E_p = x[cell_p]
    O_p = x[4608 + cell_p]
    K_p = x[9216 + row_p]
    L_p = x[9264 + row_p]
    E_n = x[cell_n]
    O_n = x[4608 + cell_n]
    K_n = x[9216 + row_n]
    L_n = x[9264 + row_n]
    if o["checks"]:
        diag["row_p_range"] = [int(row_p.min()), int(row_p.max())]
        diag["row_n_range"] = [int(row_n.min()), int(row_n.max())]
        diag["col_p_range"] = [int(col_p.min()), int(col_p.max())]
        diag["col_n_range"] = [int(col_n.min()), int(col_n.max())]

    q_p = np.ones(n, dtype=np.float64)
    q_n = -np.ones(n, dtype=np.float64)
    fo_p = q_p * pt_p / 45.0
    fo_n = q_n * pt_n / 45.0
    ipt_p = 1.0 / pt_p
    ipt_n = 1.0 / pt_n

    # ---- 3.3 lever arm (all muons)
    KB = float(tab["kb_gev_per_cm"])
    rp_p = lever_look("r_p_cm", gpt_p, aeta_p, tab)
    rp_n = lever_look("r_p_cm", gpt_n, aeta_n, tab)
    lev_p = KB * rp_p / gpt_p
    lev_n = KB * rp_n / gpt_n
    sd_p = lever_look("sigma_dphi_independent", gpt_p, aeta_p, tab)
    sd_n = lever_look("sigma_dphi_independent", gpt_n, aeta_n, tab)
    sr_p = lever_look("sigma_rel_pt", gpt_p, aeta_p, tab)
    sr_n = lever_look("sigma_rel_pt", gpt_n, aeta_n, tab)
    ind = sd_p * sd_p + sd_n * sd_n
    cor = (KB * rp_p * sr_p / gpt_p) ** 2 + (KB * rp_n * sr_n / gpt_n) ** 2
    f_pair = np.sqrt(ind / (ind + cor))

    rho_p = r_p - cen_p
    rho_n = r_n - cen_n

    # ---- generated phi difference (needed by N/Nnp and by the pass weight)
    d_gen = ((phi_n - phi_p + PI) % TWO_PI) - PI
    dpos = (d_gen >= 0).astype(np.int64)

    cdphi = pair["cdphi"]
    w = pair["w"]
    mm = float(tab["m_mu"]) ** 2
    ch_p = np.cosh(etar_p)
    sh_p = np.sinh(etar_p)
    ch_n = np.cosh(etar_n)
    sh_n = np.sinh(etar_n)
    aetar_p = np.abs(etar_p)
    aetar_n = np.abs(etar_n)

    mass_edges = tab["mass_edges"]
    pair_pt_edges = tab["pair_pt_edges"]
    steps = tab["steps"]
    pt_min = float(tab["pt_min"])
    eta_max = float(tab["eta_max"])
    n_pt_classes = int(tab["n_pt_classes"])
    cell_eta_edges = tab["cell_eta_edges"]
    cell_pt_edges = tab["cell_pt_edges"]
    lut = cell_lut(tab["cells"])
    nb_flat = NB_ROWS * NB_PAIRPT * nbins

    pass_table = tab["pass_table"]
    if o["pass_ones"]:
        pass_table = np.ones_like(pass_table)

    hist = {}
    n_in = {}
    diag_v = {}
    kept = None

    variants = ("N", "Nnp", "B")
    for var in variants:
        if var == "B":
            rcor_p = r_p
            rcor_n = r_n
            dl = np.zeros(n, dtype=np.float64)
            cosd = cdphi
        else:
            rcor_p_n = cen_p + (1.0 + K_p) * rho_p + E_p + fo_p * O_p - L_p * ipt_p
            rcor_n_n = cen_n + (1.0 + K_n) * rho_n + E_n + fo_n * O_n - L_n * ipt_n
            rcor_p = np.where(corr_p, rcor_p_n, r_p)
            rcor_n = np.where(corr_n, rcor_n_n, r_n)
            if o["no_direction"]:
                dl = np.zeros(n, dtype=np.float64)
                cosd = cdphi
            else:
                drv_p_n = rho_p * (1.0 + K_p)
                drv_n_n = rho_n * (1.0 + K_n)
                drv_p = np.where(corr_p, drv_p_n, rho_p)
                drv_n = np.where(corr_n, drv_n_n, rho_n)
                rot_p = q_p * lev_p * drv_p
                rot_n = q_n * lev_n * drv_n
                dl = rot_n - rot_p
                sgn = np.where(d_gen >= 0, 1.0, -1.0)
                d_rec = sgn * np.arccos(np.clip(cdphi, -1.0, 1.0))
                a = d_gen + f_pair * (d_rec - d_gen)
                cosd = np.cos(a) * np.cos(dl) - np.sin(a) * np.sin(dl)

        good_p = (r_p > -1.5) & (rcor_p > -1.0)
        good_n = (r_n > -1.5) & (rcor_n > -1.0)
        good = good_p & good_n
        ptc_p = gpt_p / (1.0 + np.where(good_p, rcor_p, 0.0))
        ptc_n = gpt_n / (1.0 + np.where(good_n, rcor_n, 0.0))

        # ---- 3.5 mass
        e_p = np.sqrt(ptc_p * ptc_p * ch_p * ch_p + mm)
        e_n = np.sqrt(ptc_n * ptc_n * ch_n * ch_n + mm)
        mass2 = 2.0 * mm + 2.0 * (e_p * e_n - ptc_p * ptc_n * (cosd + sh_p * sh_n))
        mass = np.sqrt(np.maximum(mass2, 0.0))

        # ---- 3.6 row
        pbar = (ptc_p + ptc_n) / 2.0
        abar = (aetar_p + aetar_n) / 2.0
        valid = ((ptc_p > pt_min) & (ptc_n > pt_min) &
                 (aetar_p < eta_max) & (aetar_n < eta_max) &
                 (abar >= cell_eta_edges[0]) & (abar < cell_eta_edges[-1]) &
                 (pbar >= cell_pt_edges[0]) & (pbar < cell_pt_edges[-1]))
        ieta = np.searchsorted(cell_eta_edges, abar, side="right") - 1
        iptb = np.searchsorted(cell_pt_edges, pbar, side="right") - 1
        cell = ieta * n_pt_classes + iptb
        row = np.where(valid, lut[np.clip(cell, 0, 63)], -1)
        b = np.where(good & (row >= 0), row, -1)

        # ---- 3.7 weights
        if var == "N":
            bsafe = np.clip(b, 0, NB_ROWS - 1)
            wt = w * pass_table[dpos, bsafe]
        else:
            wt = w

        # ---- 3.8 selection
        sel = ((b >= 0) &
               (mass >= mass_edges[0]) & (mass < mass_edges[-1]) &
               (np.minimum(ptc_p, ptc_n) >= steps[0]) &
               (np.maximum(ptc_p, ptc_n) >= steps[1]))

        # ---- 3.9 bins
        ptp = np.sqrt(np.maximum(ptc_p * ptc_p + ptc_n * ptc_n
                                 + 2.0 * ptc_p * ptc_n * cosd, 0.0))
        ipair = np.clip(np.searchsorted(pair_pt_edges, ptp, side="right") - 1, 0, 13)
        imass = np.clip(np.searchsorted(mass_edges, mass, side="right") - 1, 0, nbins - 1)

        bb = b[sel]
        ii = ipair[sel]
        jj = imass[sel]
        ww = wt[sel]
        flat = (bb * NB_PAIRPT + ii) * nbins + jj
        h0 = np.bincount(flat, weights=ww, minlength=nb_flat)
        h1 = np.bincount(flat, weights=ww * ww, minlength=nb_flat)
        hist[var] = np.stack([h0.reshape(NB_ROWS, NB_PAIRPT, nbins),
                              h1.reshape(NB_ROWS, NB_PAIRPT, nbins)])
        n_in[var] = int(np.count_nonzero(sel))

        if o["checks"]:
            dv = {}
            dv["n_entering"] = int(np.count_nonzero(sel))
            dv["good_false_share"] = float(1.0 - np.count_nonzero(good) / n)
            dv["cosd_min"] = float(np.min(cosd))
            dv["cosd_max"] = float(np.max(cosd))
            dv["n_cosd_out"] = int(np.count_nonzero((cosd < -1 - 1e-12) | (cosd > 1 + 1e-12)))
            # pairs entering must have b in 0..11, mass in range, ipair in 0..13
            dv["b_range"] = [int(bb.min()) if bb.size else None, int(bb.max()) if bb.size else None]
            dv["ipair_range"] = [int(ii.min()) if ii.size else None, int(ii.max()) if ii.size else None]
            dv["mass_min_entering"] = float(mass[sel].min()) if bb.size else None
            dv["mass_max_entering"] = float(mass[sel].max()) if bb.size else None
            dv["mass_in_range"] = bool(np.all((mass[sel] >= mass_edges[0]) & (mass[sel] < mass_edges[-1])))
            diag_v[var] = dv

        if o["collect"] and var == o["collect_var"]:
            kept = dict(variant=var, b=b, mass=mass, ptp=ptp, ipair=ipair, imass=imass,
                        sel=sel, good=good, cosd=cosd, ptc_p=ptc_p, ptc_n=ptc_n,
                        etar_p=etar_p, etar_n=etar_n, wt=wt, row=row, ieta=ieta,
                        iptb=iptb, valid=valid)

        # free per-variant large arrays before the next variant
        if var != "B":
            del rcor_p, rcor_n

    res = {"hist": hist, "n_in": n_in, "n_pairs": int(n)}
    if o["checks"]:
        res["diag_variants"] = diag_v
        res["diag"] = diag
    if o["collect"]:
        res["pairs"] = kept
    return res
