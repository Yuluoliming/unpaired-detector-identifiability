# -*- coding: utf-8 -*-
"""The ten points of dc_width.py read on the MODEL with the term on: is the data's effect smaller than the
simulation's, or was the toy of fd_predict.py too simple?  (probe; GPU for the chain, CPU for the statistic)

Label: probe, sandbox; my check (Fable).  The model of record is not changed.  Data readings are not results.

Why.  Two readings of the size of "the stored direction follows the momentum error" disagree:
    fd_predict.py      the simulation's maps on the data's own pairs (a toy: Gaussian momentum error of the
                       simulation's size, no radiative tail, no extra smearing, no background) give ten points that
                       one lever arm of 13.82 +- 0.09 cm describes; the data's ten points give 12.14 +- 0.22 cm.
    fd_class_by_eta.py the J/psi group rows of step two, with the term in the model chain, ask in the barrel for
                       1.05 +- 0.04 times the simulation's lever arm when every random momentum error turns the
                       direction (driver "all").
The first says "data 12% below the simulation", the second "data equal to the simulation".  They use different
statistics (central 68% half-width against window variance) and different models (toy against chain).  Here the
statistic of the first is applied to the model of the second, so that only one thing differs at a time.

What is computed.  dc_width.measure, generalised to weighted pairs:  R = (sigma68(D > 0) / sigma68(D < 0))^2 of the
mass in m0 +- 0.10 GeV, 0.5 MeV bins, per class of the outermost |eta| (0-0.6, 0.6-1.2) and per fifth of |w|,
w = (pT1 + pT2) sin(D) / m0^2 from the reconstructed quantities.  The |w| edges are the data's (quantiles of the
data's pairs, as dc_width.py).  Model pairs: the J/psi pool, weight w x eps (ds_apply.py), fields of record
(eps_n2.0), term off / all / sim / weak (fd_forward.py); no background on the model's side.  Jackknife over 20
groups of pairs for the model's errors.

Known answers (written before the run):
  KT1  the weighted routine fed with the data's pairs, unit weights and the side bands of dc_width.py reproduces the
       ten points stored in dc_width.json (R and its error) to 1e-9.
  KT2  the |w| edges recomputed here give the stored mean |w| of the ten data points to 1e-9 (same test, other field).
Written before the run (2026-12-04; probability):
  PT1 (0.60)  driver "all": one lever arm fitted to the model's ten points lies between 11.0 and 13.2 cm, i.e. the
              14% excess of the toy over the data (13.82 against 12.14) does not reappear.
  PT2 (0.55)  chi2 of the data's ten points against the model's (errors of both): below 30 for "all".
  PT3 (0.60)  fitted lever arm: all > sim > weak, neighbouring drivers apart by 4% to 12%.
  PT4 (0.70)  term off: fitted lever arm between -1 and +3 cm (the toy with lever arm zero gave 1.0 cm).
usage: python -B fd_tenpoints.py -> fd_tenpoints.json
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fd_forward as FF  # noqa: E402
import dc_origin as O  # noqa: E402
import dc_width as W  # noqa: E402

ND, P, DA, DS = FF.ND, FF.P, FF.DA, FF.DS
M0, WIN, BW, ETA_EDGES, NW, NGR = W.M0_J, 0.10, 0.0005, (0.0, 0.6, 1.2), 5, W.NG
BANDS = ((-0.26, -0.17), (0.17, 0.26))


def edges_of(w, outer, inwin):
    out = []
    aw = np.abs(w)
    for ie in range(len(ETA_EDGES) - 1):
        se = (outer >= ETA_EDGES[ie]) & (outer < ETA_EDGES[ie + 1])
        e = np.quantile(aw[se & inwin], np.linspace(0.0, 1.0, NW + 1))
        e[0], e[-1] = 0.0, np.inf
        out.append(e)
    return out


def measure_w(m, wgt, w, outer, grp, bands, edges):
    """dc_width.measure with pair weights and given |w| edges."""
    x = m - M0
    inwin = (x >= -WIN) & (x < WIN)
    nbin = int(round(2 * WIN / BW))
    ib = np.clip(((x + WIN) / BW).astype(np.int64), 0, nbin - 1)
    aw = np.abs(w)
    out = []
    for ie in range(len(ETA_EDGES) - 1):
        se = (outer >= ETA_EDGES[ie]) & (outer < ETA_EDGES[ie + 1])
        for iw in range(NW):
            sw = se & (aw >= edges[ie][iw]) & (aw < edges[ie][iw + 1])
            H, B = np.zeros((2, NGR, nbin)), np.zeros((2, NGR, 2))
            for o, so in enumerate((sw & (w < 0), sw & (w > 0))):
                s = so & inwin
                H[o] = np.bincount(grp[s] * nbin + ib[s], weights=wgt[s], minlength=NGR * nbin).reshape(NGR, nbin)
                if bands is not None:
                    for b, (b0, b1) in enumerate(bands):
                        t = so & (x >= b0) & (x < b1)
                        B[o, :, b] = np.bincount(grp[t], weights=wgt[t], minlength=NGR)

            def ratio(Hs, Bs):
                a, _ = W.s68(Hs[1], Bs[1], -WIN, BW, bands)
                b, _ = W.s68(Hs[0], Bs[0], -WIN, BW, bands)
                return (a / b) ** 2

            R = ratio(H.sum(axis=1), B.sum(axis=1))
            jk = np.array([ratio(H.sum(axis=1) - H[:, g], B.sum(axis=1) - B[:, g]) for g in range(NGR)])
            sel = sw & inwin
            out.append({"outer_abs_eta": [float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1])], "w_class": iw,
                        "mean_abs_w": float((wgt[sel] * aw[sel]).sum() / wgt[sel].sum()), "R": float(R),
                        "R_error": float(math.sqrt((NGR - 1) / NGR * np.sum((jk - jk.mean()) ** 2))),
                        "weight_positive": float(H[1].sum()), "weight_negative": float(H[0].sum())})
    return out


def model_pairs(chain, x):
    """Per pair of the chain at the fields x: mass, w, outermost |eta| (numpy)."""
    m, wp, outer = [], [], []
    with torch.no_grad():
        for a in range(0, chain.n, FF.CHUNK):
            sl = slice(a, min(a + FF.CHUNK, chain.n))
            vals = chain.gather(x, sl)
            p = []
            for k, s in enumerate("pn"):
                r, c = getattr(chain, "r_" + s)[sl], getattr(chain, "c_" + s)[sl]
                E, Od, K, L = vals[4 * k:4 * k + 4]
                rp = torch.where(getattr(chain, "corr_" + s)[sl], c + (1.0 + K) * (r - c) + E + getattr(chain, "fo_" + s)[sl] * Od - L * getattr(chain, "ipt_" + s)[sl], r)
                p.append(getattr(chain, "gpt_" + s)[sl] / (1.0 + rp))
            ca, sa = chain.cos_a[sl], chain.sin_a[sl]
            if chain.mode == "off":
                sind = sa
            else:
                dp, dn = chain.rotation(vals, sl)
                dl = dn - dp
                sind = sa * torch.cos(dl) + ca * torch.sin(dl)
            m.append(chain.mass(vals, sl).cpu().numpy())
            wp.append(((p[0] + p[1]) * sind / M0 ** 2).cpu().numpy())
            outer.append(torch.maximum(torch.asinh(chain.sh_p[sl].abs()), torch.asinh(chain.sh_n[sl].abs())).cpu().numpy())
    return np.concatenate(m), np.concatenate(wp), np.concatenate(outer)


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe, sandbox; data readings are not results", "model": {}}
    # ---- data: the stored ten points, the edges, and the known answers
    stored = json.load(open(os.path.join(os.path.dirname(HERE), "2026-12-03_displaced_charmonium", "dc_width.json"), encoding="utf-8"))["J/psi"]
    PJ = W.pairs(O.load("charm"), M0 - 0.27, M0 + 0.27)
    wj, oj = W.geometry(PJ, M0)
    inwin = np.abs(PJ["m"] - M0) < WIN
    inwin = (PJ["m"] - M0 >= -WIN) & (PJ["m"] - M0 < WIN)
    edges = edges_of(wj, oj, inwin)
    mine = measure_w(PJ["m"], np.ones(PJ["m"].size), wj, oj, PJ["grp"], BANDS, edges)
    kt1 = max(max(abs(a["R"] - b["R"]), abs(a["R_error"] - b["R_error"])) for a, b in zip(mine, stored["points"]))
    kt2 = max(abs(a["mean_abs_w"] - b["mean_abs_w"]) for a, b in zip(mine, stored["points"]))
    out["known_answers"] = {"KT1": {"largest_difference": kt1, "pass": bool(kt1 < 1e-9)}, "KT2": {"largest_difference": kt2, "pass": bool(kt2 < 1e-9)}}
    out["data"] = {"points": stored["points"], "one_parameter": stored["fits"]["one_parameter"], "edges": [[float(v) for v in e[:-1]] for e in edges]}
    log("data: %d pairs in m0 +- 0.27 ; KT1 %.1e -> %s ; KT2 %.1e -> %s   (%.0f s)" % (PJ["m"].size, kt1, kt1 < 1e-9, kt2, kt2 < 1e-9, time.time() - t0))
    del PJ
    if not (kt1 < 1e-9 and kt2 < 1e-9):
        log("a known answer is not met: the model is not read")
        json.dump(out, open(os.path.join(HERE, "fd_tenpoints.json"), "w", encoding="utf-8"), indent=1)
        return
    dpts = stored["points"]
    Rd, Ed = np.array([p["R"] for p in dpts]), np.array([p["R_error"] for p in dpts])
    # ---- model
    maps = dict(np.load(os.path.join(HERE, "fd_measure_maps.npz")))
    x0 = FF.T64(np.load(os.path.join(DS, "ds_apply_fields.npz"))["eps_n2p0"])
    path = ND.NJ.RES["J"]["cache"]
    chain = FF.Chain3(path, maps)
    net, sc = P.load_net(os.path.join(DS, "ds_pass_net.pt"))
    k = DA.model_kinematics(path)
    wgt = chain.w.cpu().numpy() * DA.eps_net(net, sc, k["D"], k["ptp"], k["ptn"], k["ep"], k["en"])
    grp = (np.arange(chain.n) % NGR).astype(np.int64)
    for name in ("off", "all", "sim", "weak"):
        chain.mode = name
        m, wp, outer = model_pairs(chain, x0)
        pts = measure_w(m, wgt, wp, outer, grp, None, edges)
        f = W.fits(pts)
        Rm, Em = np.array([p["R"] for p in pts]), np.array([p["R_error"] for p in pts])
        chi = float(np.sum((Rd - Rm) ** 2 / (Ed ** 2 + Em ** 2)))
        chi_in = float(np.sum(((Rd - Rm) ** 2 / (Ed ** 2 + Em ** 2))[:NW]))
        out["model"][name] = {"points": pts, "fits": f, "chi2_data_against_model": chi, "chi2_inner_class": chi_in, "chi2_outer_class": chi - chi_in,
                              "pulls": [float(v) for v in (Rd - Rm) / np.sqrt(Ed ** 2 + Em ** 2)]}
        one = f["one_parameter"]
        log("model %-4s: one lever arm %.3f +- %.3f cm (chi2 %.1f / %d) ; data's ten points against the model's: chi2 %.1f (inner %.1f, outer %.1f)   (%.0f s)"
            % (name, one["r_p_cm"], one["r_p_error_cm"], one["chi2"], one["ndf"], chi, chi_in, chi - chi_in, time.time() - t0))
        log("      R model: %s" % " ".join("%.4f" % v for v in Rm))
        log("      pulls  : %s" % " ".join("%+.2f" % v for v in out["model"][name]["pulls"]))
        del m, wp, outer
    chain.mode = "off"
    log("      R data : %s   (one lever arm %.3f +- %.3f cm)" % (" ".join("%.4f" % v for v in Rd), out["data"]["one_parameter"]["r_p_cm"], out["data"]["one_parameter"]["r_p_error_cm"]))
    rp = {n: out["model"][n]["fits"]["one_parameter"]["r_p_cm"] for n in out["model"]}
    step = [rp["all"] / rp["sim"] - 1.0, rp["sim"] / rp["weak"] - 1.0]
    out["predictions"] = {
        "PT1": {"lever_arm_all_cm": rp["all"], "data_cm": out["data"]["one_parameter"]["r_p_cm"], "hit": bool(11.0 <= rp["all"] <= 13.2)},
        "PT2": {"chi2_all": out["model"]["all"]["chi2_data_against_model"], "hit": bool(out["model"]["all"]["chi2_data_against_model"] < 30.0)},
        "PT3": {"lever_arms_all_sim_weak_cm": [rp["all"], rp["sim"], rp["weak"]], "relative_steps": step, "hit": bool(all(0.04 <= s <= 0.12 for s in step))},
        "PT4": {"lever_arm_off_cm": rp["off"], "hit": bool(-1.0 <= rp["off"] <= 3.0)}}
    log("predictions: " + json.dumps(out["predictions"]))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "fd_tenpoints.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
