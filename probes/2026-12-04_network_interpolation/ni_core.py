# -*- coding: utf-8 -*-
"""The network route's response of one chunk of pairs, written out once more without the chain (probe).

Label: probe; my implementation (Fable).  It repeats, on the raw chunk of g3fit3_gpu.make_chunk, what
ns_step2.Chain2 / fd_forward.Chain3 / nt_model.ChainT do on a cache of selected pairs:
    r' = c + (1 + K(eta)) (r - c) + E(eta, phi) + q (pT / 45) O(eta, phi) - L(eta) / pT          (corrected muons)
    phi_stored = phi_gen + f x d_phi(kernel) + q x KB x r_p x rho / pT,   rho = (1 + K)(r - c)   ("all")
    pair:  D' = D_gen + f_pair (D_kernel - D_gen) + rotation(mu-) - rotation(mu+)
The fields are looked up at the GENERATED eta and phi of the muon, pT in the O and L terms is the generated pT.
Known answer (ni_ka.py): on the same pairs the masses equal those of nt_model.ChainT to 1e-10 GeV, for the main
model, for the driver "sim", without the split, and with the term off.
No import of the project's engines here, so that the check can load it next to the chain.
"""
import json
import math

import numpy as np
import torch

KB = 0.011392
NEg, NPg = 48, 96
NG = NEg * NPg
F64 = torch.float64
MAP_KEYS = ("eta_edges", "pt_edges", "mean_pt", "r_p_cm", "r_p_error_cm", "sigma_rel_pt", "sigma_dphi_independent", "n")


def load_map(path):
    d = json.load(open(path, encoding="utf-8"))
    return {k: np.array(d[k], dtype=np.float64) for k in MAP_KEYS}


def lookup(maps, key, pt, aeta):
    """Map value per muon: |eta| class, linear in ln pT between the bins' mean pT, constant outside (fd_predict.lookup)."""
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


def prep(ch, g, maps):
    """Everything of a chunk that does not depend on the fields, in (positive, negative) order.
    ch: the chunk of make_chunk; g: group4 of the generated eta (2n,), 4 = not corrected."""
    n, pos1 = int(ch["n"]), ch["pos1"]
    dev = ch["r"].device
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=dev)
    pn = lambda a: (torch.where(pos1, a[:n], a[n:]), torch.where(pos1, a[n:], a[:n]))
    pre = {"n": n}
    for name, a in (("r", ch["r"].to(F64)), ("c", ch["center"].to(F64)), ("gpt", ch["gpt"].to(F64)), ("ptd", ch["pt"].to(F64)), ("eg", ch["eta"].to(F64)),
                    ("pg", ch["phi"].to(F64)), ("er", ch["eta_r"].to(F64)), ("g", g)):
        pre[name + "_p"], pre[name + "_n"] = pn(a)
    ind = cor = 0.0
    for s, q in (("p", 1.0), ("n", -1.0)):
        eg, pg, ptd, er = pre["eg_" + s], pre["pg_" + s], pre["ptd_" + s], pre["er_" + s]
        corr = pre["g_" + s] < 4
        row = torch.clamp(((eg + 2.4) * (48 / 4.8)).to(torch.int64), 0, 47)
        col = torch.clamp(((pg + np.pi) * (96 / (2.0 * np.pi))).to(torch.int64), 0, 95)
        pre["corr_" + s], pre["row_" + s], pre["cell_" + s] = corr, row, row * 96 + col
        pre["fo_" + s] = torch.where(corr, q * ptd / 45.0, torch.zeros_like(ptd))
        pre["ipt_" + s] = 1.0 / ptd
        pre["ch_" + s], pre["sh_" + s] = torch.cosh(er), torch.sinh(er)
        gp, ae = pre["gpt_" + s].cpu().numpy(), np.abs(eg.cpu().numpy())
        rp = lookup(maps, "r_p_cm", gp, ae)
        pre["lev_" + s] = T(KB * rp / gp)
        ind = ind + lookup(maps, "sigma_dphi_independent", gp, ae) ** 2
        cor = cor + (KB * rp * lookup(maps, "sigma_rel_pt", gp, ae) / gp) ** 2
    pg_p, pg_n = pre["pg_p"].cpu().numpy(), pre["pg_n"].cpu().numpy()
    cd = ch["cdphi"].to(F64).cpu().numpy()
    d_gen = (pg_n - pg_p + math.pi) % (2.0 * math.pi) - math.pi                 # phi(mu-) - phi(mu+), generated
    sgn = np.where(d_gen >= 0, 1.0, -1.0)
    d_rec = sgn * np.arccos(np.clip(cd, -1.0, 1.0))                              # the kernel's opening angle
    a = d_gen + np.sqrt(ind / (ind + cor)) * (d_rec - d_gen)
    pre["cos_split"], pre["sin_split"] = T(np.cos(a)), T(np.sin(a))
    cdt = ch["cdphi"].to(F64)
    pre["cos_kern"], pre["sin_kern"] = cdt, T(sgn) * torch.sqrt(torch.clamp(1.0 - cdt * cdt, min=0.0))
    pre["d_gen"] = d_gen
    return pre


def kin(pre, x=None, mode="all", split=True):
    """Corrected pT of the positive and of the negative muon, cos of the pair's opening angle in phi, both muons good.
    x: None (bare kernel) or the unknown vector [E, O, K, L]; mode 'all' | 'sim' | 'off'; split: the kernel's own
    direction residual of the pair times f_pair."""
    p, rot, good = {}, {}, {}
    for s, q in (("p", 1.0), ("n", -1.0)):
        r, c, corr = pre["r_" + s], pre["c_" + s], pre["corr_" + s]
        rho = r - c
        if x is None:
            rp, drive = r, rho
        else:
            cell, row = pre["cell_" + s], pre["row_" + s]
            K = x[2 * NG + row]
            rp = torch.where(corr, c + (1.0 + K) * rho + x[cell] + pre["fo_" + s] * x[NG + cell] - x[2 * NG + NEg + row] * pre["ipt_" + s], r)
            drive = torch.where(corr, rho * (1.0 + K), rho) if mode == "all" else rho
        good[s] = (r > -1.5) & (rp > -1.0)
        p[s] = pre["gpt_" + s] / (1.0 + torch.where(good[s], rp, torch.zeros_like(rp)))
        rot[s] = q * pre["lev_" + s] * drive
    if mode == "off":
        cosd = pre["cos_kern"]
    else:
        dl = rot["n"] - rot["p"]
        ca, sa = (pre["cos_split"], pre["sin_split"]) if split else (pre["cos_kern"], pre["sin_kern"])
        cosd = ca * torch.cos(dl) - sa * torch.sin(dl)
    return p["p"], p["n"], cosd, good["p"] & good["n"]


def mass(pre, pp, pn, cosd, m_mu):
    mm = m_mu * m_mu
    e1 = torch.sqrt(pp * pp * pre["ch_p"] ** 2 + mm)
    e2 = torch.sqrt(pn * pn * pre["ch_n"] ** 2 + mm)
    return torch.sqrt(torch.clamp(2.0 * mm + 2.0 * (e1 * e2 - pp * pn * (cosd + pre["sh_p"] * pre["sh_n"])), min=0.0))
