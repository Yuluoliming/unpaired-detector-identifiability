# -*- coding: utf-8 -*-
"""FND6c core -- section 2.1 of the FND6c task book, moved verbatim from _audit/FND6c/fnd6c.py."""
import math

import numpy as np
import torch

N_BOOT_F = 50                    # paired bootstrap replicas
SEED_BOOT_F = 30262001           # event weights, shared by the model and by every sample
SEED_FAKE = 30262002             # one kernel draw used as a stand-in for full simulation in S1
N_STAND = 100                    # stand-in samples: kernel draws in place of full simulation
SEED_STAND = 30263000            # stand-in sample j uses SEED_STAND + j
# name: (theta as keyword arguments of Theta, parameters scanned, true values)
INJ_F = {
    "N0": ({}, ("A", "kappa", "c_all", "c_bar", "d_all"),
           {"A": 0.0, "kappa": 0.0, "c_all": 0.0, "c_bar": 0.0, "d_all": 0.0}),
    "A2": ({"a": 1.0e-3}, ("A",), {"A": 1.0e-3}),
    "A3": ({"a": -1.0e-3}, ("A",), {"A": -1.0e-3}),
    "A1": ({"a": 2.0e-4}, ("A",), {"A": 2.0e-4}),
    "K2": ({"kappa": 0.05}, ("kappa",), {"kappa": 0.05}),
    "K3": ({"kappa": -0.05}, ("kappa",), {"kappa": -0.05}),
    "K4": ({"kappa": 0.08}, ("kappa",), {"kappa": 0.08}),
    "K1": ({"kappa": 0.02}, ("kappa",), {"kappa": 0.02}),
    "M3": ({"c": 1.0e-3}, ("c_all",), {"c_all": 1.0e-3}),
    "M4": ({"c": -1.0e-3}, ("c_all",), {"c_all": -1.0e-3}),
    "M2": ({"c": [1.0e-3, 0.0]}, ("c_bar",), {"c_bar": 1.0e-3}),
    "M5": ({"c": [-1.0e-3, 0.0]}, ("c_bar",), {"c_bar": -1.0e-3}),
    "M1": ({"c": [3.0e-4, 0.0]}, ("c_bar",), {"c_bar": 3.0e-4}),
    "D1": ({"d": 1.0e-3}, ("d_all", "A", "kappa"), {"d_all": 1.0e-3, "A": 0.0, "kappa": 0.0}),
}
SLOPE_F = {"A": ("A3", "A1", "A2"), "kappa": ("K3", "K1", "K2", "K4"),
           "c_all": ("M4", "M3"), "c_bar": ("M5", "M1", "M2")}


def load_curves(path):
    """Model curves and model errors saved by FND6b."""
    with np.load(path) as z:
        curves = {p: {"O1": z[p + "_O1"].copy(), "O2": z[p + "_O2"].copy()}
                  for p in ("A", "kappa", "c_all", "c_bar", "d_all")}
        em = {"O1": z["em_O1"].copy(), "O2": z["em_O2"].copy()}
    return curves, em


def world_f(F, cz, nmu_rows, grid, stride=1):
    """The pairs of F.build_world with their full-simulation reconstruction (2n muons, float64)."""
    W = F.build_world(cz, nmu_rows, grid, stride)
    cg = np.asarray(grid.assign(cz["gen_pt1"], cz["gen_eta1"], cz["gen_pt2"], cz["gen_eta2"])["cell"])
    keep = np.zeros(cg.size, dtype=bool)
    for c in F.CELLS:
        keep[np.flatnonzero(cg == c)[:F.CAP_PER_CELL]] = True
    world = np.flatnonzero(keep)
    idx = world[np.asarray(nmu_rows)[world] == 2][::stride]
    if idx.size != W["n"]:
        raise RuntimeError("world_f: index does not match build_world")
    W["gpt"] = np.concatenate([cz["gen_pt1"][idx], cz["gen_pt2"][idx]]).astype(np.float64)
    if not np.array_equal(W["gpt"].astype(np.float32), W["pt"]):
        raise RuntimeError("world_f: generator pt does not match build_world")
    for k in ("pt", "eta", "phi"):
        W["r" + k] = np.concatenate([cz["reco_%s1" % k][idx], cz["reco_%s2" % k][idx]]).astype(np.float64)
    rq = np.concatenate([cz["reco_q1"][idx], cz["reco_q2"][idx]]).astype(np.int64)
    W["n_q_flip"] = int(np.count_nonzero(rq != W["q"].astype(np.int64)))
    W["n_rpt_bad"] = int(np.count_nonzero(~(W["rpt"] > 0.0)))
    return W


def kernel_center(MC, kernel, W):
    """Kernel residual at u = 1/2 of every muon of the world (float64), as on the model side."""
    tq, tpt, teta, tphi = (torch.as_tensor(W[k]) for k in ("q", "pt", "eta", "phi"))
    layer = MC.B0sCorrection(kernel).eval()
    with torch.no_grad():
        _, center = layer.parts(tq, tpt, teta, tphi, torch.full((W["q"].size,), 0.5, dtype=torch.float32))
    return center.numpy().astype(np.float64)


def injected_pt(MC, W, center, r_base, theta):
    """Reconstructed pt of every muon after the layer's formula is applied to the residual r_base."""
    rp = MC.corrected_residual(r_base, center, W["q"], W["pt"], W["eta"], W["phi"], theta)
    good = rp > -1.0
    return W["gpt"] / (1.0 + np.where(good, rp, 0.0)), good


def pair_index(F, grid, pt1, eta1, pt2, eta2, m, o2):
    """What F.fill uses of one set of pairs, computed once: flat bins and the window."""
    cell = np.asarray(grid.assign(pt1, eta1, pt2, eta2)["cell"], dtype=np.int64)
    b20 = np.floor((m - 70.0) / 0.02)
    ok = np.isin(cell, F.CELLS) & (b20 >= 0) & (b20 < 2000)
    row = np.searchsorted(np.asarray(F.CELLS), cell[ok])
    b = b20[ok].astype(np.int64)
    mm = m[ok]
    win = (mm >= F.WIN_LO) & (mm < F.WIN_HI)
    return {"ok": ok, "i01": row * 400 + b // 5, "win": win,
            "k": np.asarray(o2)[ok][win].astype(np.int64), "mw": mm[win]}


def fill_w(ix, w):
    """h01 (6, 400) and the O2 sums (24) of one set of pairs with one weight per pair."""
    ww = np.asarray(w, dtype=np.float64)[ix["ok"]]
    h01 = np.bincount(ix["i01"], weights=ww, minlength=2400).reshape(6, 400)
    wk = ww[ix["win"]]
    sm = np.bincount(ix["k"], weights=wk * ix["mw"], minlength=24)
    sw = np.bincount(ix["k"], weights=wk, minlength=24)
    return h01, sm, sw


def boot_weights(n, n_boot, seed):
    """One Poisson weight per pair of the world and per replica: (n_boot, n) float32."""
    return np.random.default_rng(seed).poisson(1.0, (n_boot, n)).astype(np.float32)


def model_replicas(MC, F, B, FIT, W, C, grid, wt):
    """Model observables at theta = 0: central, and under each row of the weights wt."""
    n_rep, nb = C["r"].shape[0], wt.shape[0]
    zero = MC.Theta()
    H20, SM, SW = np.zeros((6, 2000)), np.zeros(24), np.zeros(24)
    HB, SMB, SWB = np.zeros((nb, 6, 400)), np.zeros((nb, 24)), np.zeros((nb, 24))
    for k in range(n_rep):
        p1, e1, p2, e2, m, ok = F.model_pairs(MC, W, C, k, zero)
        a = (p1[ok], e1[ok], p2[ok], e2[ok], m[ok], C["o2"][k][ok])
        h20, _, sm, sw = F.fill(grid, *a)
        H20 += h20
        SM += sm
        SW += sw
        ix = pair_index(F, grid, *a)
        for b in range(nb):
            h01, smb, swb = fill_w(ix, wt[b][ok])
            HB[b] += h01
            SMB[b] += smb
            SWB[b] += swb
    h20 = H20 / n_rep
    o1, nmin, starts = F.o1_central(B, FIT, h20, H20 / (n_rep * n_rep))
    v01 = h20.reshape(6, 400, 5).sum(axis=2)
    c1 = np.array([F.o1_column(B, FIT, HB[b] / n_rep, v01, starts) for b in range(nb)])
    c2 = np.array([F.o2_means(SMB[b], SWB[b]) for b in range(nb)])
    return {"O1": o1, "O2": F.o2_means(SM, SW), "c1": c1, "c2": c2, "n_minima": nmin,
            "sum": float(h20.sum())}


def f_sample(MC, F, B, FIT, W, center, r_base, eta_r, phi_r, theta, grid, wt):
    """Observables of one sample: the layer's formula applied to the residual r_base of every muon;
    eta_r, phi_r: reconstructed angles.  Replicas use the rows of wt."""
    n = W["n"]
    pt, good = injected_pt(MC, W, center, r_base, theta)
    ok = good[:n] & good[n:]
    a = [x[ok] for x in (pt[:n], eta_r[:n], phi_r[:n], pt[n:], eta_r[n:], phi_r[n:])]
    m = F.pair_mass(*a)
    o2 = F.o2_bin(W["q"][:n][ok], a[1], a[2], a[4], a[5])
    h20, h01, sm, sw = F.fill(grid, a[0], a[1], a[3], a[4], m, o2)
    o1, nmin, starts = F.o1_central(B, FIT, h20, h20)
    ix = pair_index(F, grid, a[0], a[1], a[3], a[4], m, o2)
    nb = wt.shape[0]
    c1, c2 = np.empty((nb, 12)), np.empty((nb, 24))
    for b in range(nb):
        hb, smb, swb = fill_w(ix, wt[b][ok])
        c1[b] = F.o1_column(B, FIT, hb, h01, starts)
        c2[b] = F.o2_means(smb, swb)
    return {"O1": o1, "O2": F.o2_means(sm, sw), "c1": c1, "c2": c2, "n_minima": nmin,
            "n_pairs": int(m.size), "n_invalid": int(n - np.count_nonzero(ok)),
            "sum": float(h20.sum()), "h20": h20}


def paired_scans(F, curves, em, s, mr, params):
    """Scans of one sample against the model curves with paired errors.
    s: output of f_sample; mr: output of model_replicas (same weights)."""
    d1, d2 = s["c1"] - mr["c1"], s["c2"] - mr["c2"]
    e1, e2 = np.nanstd(d1, axis=0, ddof=1), np.nanstd(d2, axis=0, ddof=1)
    m1, m2 = np.nanmean(d1, axis=0), np.nanmean(d2, axis=0)
    u1 = np.sqrt(np.nanstd(s["c1"], axis=0, ddof=1) ** 2 + em["O1"] ** 2)
    u2 = np.sqrt(np.nanstd(s["c2"], axis=0, ddof=1) ** 2 + em["O2"] ** 2)
    em0 = {"O1": np.zeros(12), "O2": np.zeros(24)}
    pe = {"O1": s["O1"], "O2": s["O2"], "e1": e1, "e2": e2}
    out = {"e1": e1, "e2": e2, "ratio1": float(np.nanmedian(e1 / u1)), "ratio2": float(np.nanmedian(e2 / u2)),
           "n_rep_ok": int(np.count_nonzero(np.all(np.isfinite(d1), axis=1))), "scans": {}}
    for p in params:
        sc = F.scan_one(p, curves, em0, pe)
        boot = []
        for b in range(d1.shape[0]):
            peb = {"O1": s["O1"] + d1[b] - m1, "O2": s["O2"] + d2[b] - m2, "e1": e1, "e2": e2}
            boot.append(F.scan_one(p, curves, em0, peb)["theta_hat"])
        sc["boot"] = boot
        out["scans"][p] = sc
    return out


def standin_sample(MC, F, B, FIT, W, kernel, center, seed, grid, wt):
    """One kernel draw of the whole world, treated exactly like the full-simulation sample (theta = 0)."""
    tq, tpt, teta, tphi = (torch.as_tensor(W[k]) for k in ("q", "pt", "eta", "phi"))
    tz = torch.as_tensor(np.random.default_rng(seed).standard_normal((W["q"].size, 3)).astype(np.float32))
    with torch.no_grad():
        out = kernel(tq, tpt, teta, tphi, tz)
    ptk = out["pt_reco"].numpy().astype(np.float64)
    vk = ptk > 0.0
    r_k = np.where(vk, W["gpt"] / np.where(vk, ptk, 1.0) - 1.0, -2.0)
    return f_sample(MC, F, B, FIT, W, center, r_k, out["eta_reco"].numpy().astype(np.float64),
                    out["phi_reco"].numpy().astype(np.float64), MC.Theta(), grid, wt)


def standin_summary(F, rows):
    """Pulls of the stand-in samples.  rows: one dict per sample, {param: [theta_hat, err, chi2_ndf]}."""
    out = {}
    for p in ("A", "kappa", "c_all", "c_bar"):
        th = np.array([r[p][0] for r in rows], dtype=np.float64)
        er = np.array([np.nan if r[p][1] is None else r[p][1] for r in rows], dtype=np.float64)
        b = F.pull_block([float(v) if np.isfinite(v) else None for v in th / er])
        b.update({"theta_mean": float(th.mean()), "theta_sd": float(th.std(ddof=1)),
                  "err_median": float(np.nanmedian(er)),
                  "chi2_ndf_median": float(np.median([r[p][2] for r in rows]))})
        out[p] = b
    return out


def closed(sc):
    """True when the scan has a Delta chi2 = 1 crossing on both sides inside the range."""
    return bool(sc["lo"] is not None and sc["hi"] is not None)


def evaluate_f(F, res):
    """Criteria of world F.  res[name]["scans"][param]: output of paired_scans for that sample."""
    z = res["N0"]["scans"]
    out = {"closure": {}, "response": {}, "slopes": {}}
    for p in ("A", "kappa", "c_all", "c_bar"):
        s = z[p]
        out["closure"][p] = {
            "theta_hat": s["theta_hat"], "err": s["err"],
            "pull": None if s["err"] is None else s["theta_hat"] / s["err"],
            "e_boot": float(np.nanstd(np.asarray(s["boot"], dtype=np.float64), ddof=1)),
            "chi2_min": s["chi2_min"], "n_obs": s["n_obs"], "at_edge": bool(s["at_edge"])}
    q1 = all(v["pull"] is not None and abs(v["pull"]) <= 2.0 and not v["at_edge"]
             for v in out["closure"].values())
    out["reading"] = "Q1" if q1 else "Q2"
    for nm, (kw, params, true) in INJ_F.items():
        if nm in ("N0", "D1"):
            continue
        p = params[0]
        s = res[nm]["scans"][p]
        delta = s["theta_hat"] - z[p]["theta_hat"]
        db = np.asarray(s["boot"], dtype=np.float64) - np.asarray(z[p]["boot"], dtype=np.float64)
        e_d = float(np.nanstd(db, ddof=1))
        tol = None if s["err"] is None else 0.1 * abs(true[p]) + s["err"]
        ok = tol is not None and not s["at_edge"] and abs(delta - true[p]) <= tol
        out["response"][nm] = {"param": p, "true": true[p], "delta": float(delta), "e_delta": e_d,
                               "sigma": s["err"], "tol": tol, "ratio": float(delta / true[p]),
                               "z_paired": float((delta - true[p]) / e_d) if e_d > 0.0 else None,
                               "pass": bool(ok)}
    f1 = all(v["pass"] for v in out["response"].values())
    for p, names in SLOPE_F.items():
        r = [out["response"][nm] for nm in names]
        if all(v["e_delta"] > 0.0 for v in r):
            b, eb = F.wls_slope([v["true"] for v in r], [v["delta"] for v in r], [v["e_delta"] for v in r])
            out["slopes"][p] = {"slope": b, "e_slope": eb}
        else:
            out["slopes"][p] = {"slope": None, "e_slope": None}
    dn, dd = z["d_all"], res["D1"]["scans"]["d_all"]
    shift = {p: float(res["D1"]["scans"][p]["theta_hat"] - z[p]["theta_hat"]) for p in ("A", "kappa")}
    f3 = {"N0_closed": closed(dn), "D1_closed": closed(dd),
          "N0_ends": [dn["dchi2_first"], dn["dchi2_last"]], "D1_ends": [dd["dchi2_first"], dd["dchi2_last"]],
          "shift": shift, "sigma": {p: z[p]["err"] for p in ("A", "kappa")}}
    f3["pass"] = bool(not f3["N0_closed"] and not f3["D1_closed"] and
                      all(z[p]["err"] is not None and abs(shift[p]) <= z[p]["err"] for p in ("A", "kappa")))
    out["F1"] = {"pass": bool(f1), "n": len(out["response"]),
                 "n_pass": int(sum(v["pass"] for v in out["response"].values()))}
    out["F3"] = f3
    out["verdict"] = "H1" if (f1 and f3["pass"]) else "H2"
    return out


def known_answers_f(F):
    """Known answers of evaluate_f on two made-up result sets."""
    g = np.linspace(-1.0, 1.0, 5)

    def sc(th, err, k, both=True):
        return {"theta_hat": th, "err": err, "lo": th - err if both else None, "hi": th + err,
                "at_edge": False, "chi2_min": 9.0, "n_obs": 12, "dchi2_first": 0.3, "dchi2_last": 0.2,
                "boot": list(th + k * err * 0.01 * g)}

    def make(kappa0, bad):
        sig = {"A": 7.0e-5, "kappa": 0.011, "c_all": 1.0e-4, "c_bar": 1.5e-4, "d_all": 4.0e-3}
        zero = {"A": 1.0e-5, "kappa": kappa0, "c_all": -2.0e-5, "c_bar": 3.0e-5, "d_all": 5.0e-4}
        res = {"N0": {"scans": {p: sc(zero[p], sig[p], 1.0, both=(p != "d_all")) for p in zero}}}
        for i, (nm, (kw, params, true)) in enumerate(INJ_F.items()):
            if nm == "N0":
                continue
            res[nm] = {"scans": {}}
            for p in params:
                off = 2.0e-4 if (bad and nm == "A2") else 0.0
                res[nm]["scans"][p] = sc(zero[p] + 1.02 * true[p] + off, sig[p], 2.0 + 0.1 * i,
                                         both=(p != "d_all"))
        return res

    a, b = evaluate_f(F, make(0.03, True)), evaluate_f(F, make(0.01, False))
    return [a["verdict"], a["reading"], a["F1"]["n_pass"], a["F3"]["pass"],
            b["verdict"], b["reading"], b["F1"]["n_pass"], b["F3"]["pass"],
            b["slopes"]["A"]["slope"], b["slopes"]["kappa"]["slope"], b["response"]["K2"]["ratio"]]
