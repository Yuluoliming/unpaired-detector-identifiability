# -*- coding: utf-8 -*-
"""T8a-r3 Y7: redo the V8 with-background uncorrected prediction on the Y2-fixed chain.

Chain (all keyed, R18): V6 embed truth pair -> one keyed FSR kernel entry per
pair (keyedchain world mode) -> keyed B0 copies (n_os) -> acceptance -> D48 cell
-> mass histogram.  Truth pair / repetition / B0 randomness is derived from the
pair key only, so the result is permutation invariant (R19).

  jpsi / psi2s : input kinematics rebuilt at the PDG mass, FSR kernel v1.
  Upsilon 1S/2S/3S : each pair rebuilt at the component mass, one kernel entry
      per component, 2S/3S entries scaled by
      r = ln(m_nS^2/m_mu^2)/ln(m_1S^2/m_mu^2) = 1.01286 / 1.02011 (T8a-r2 W3).
  Z : truth pair rebuilt at its own m0 (radiative line-shape draw from
      work/priors/fsr_v2/z_mass_table_v2.npz, stored in the truth file), FSR
      kernel v2, six usable cells (e0_p3 and e3_p3 excluded).

Normalisation and fits follow T8a-r V8 and T8a-r2 W3: per cell the signal
histogram is scaled to the data anchor yield density, the fixed-parameter data
background is added, and the prediction is fitted with the same model as the
data.  M0 is the pre-registered estimator; M1/M2 are reported only.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))

from otus_fastsim.anchors import cells as cellgrid          # noqa: E402
from otus_fastsim.anchors import fit as anchorfit          # noqa: E402
from otus_fastsim.closure import keyedchain as kc          # noqa: E402
from otus_fastsim.closure.keyed_rng import event_key       # noqa: E402
from otus_fastsim.closure.pseudo import load_b0            # noqa: E402
from otus_fastsim.truth.fsr_kernel import FsrKernel        # noqa: E402
from otus_fastsim.truth.rebuild import rebuild_at_mass_4vec  # noqa: E402
import t8a_r3_y6 as Y6                                     # noqa: E402
import t8a_r3_ladder_onia as LON                           # noqa: E402

import torch
torch.set_num_threads(1)

VDIR = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3")
WORK = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_y6y7")
DATA_HIST = os.path.join(r"D:\otus_program_data\otus_fastsim\anchors", "data_hist_v2.npz")
V2_ALPHA = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r", "V2_alpha_n.json")
U4 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U4_anchor_fits.json")
V3_Z = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r", "V3_z_errors.json")
KERN_V1 = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2", "fsr_kernel_v1.npz")
KERN_V2 = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2", "fsr_kernel_v2.npz")
SHA_CACHE = os.path.join(WORK, "y7_input_sha256.json")

TRUTH_SUB = {"jpsi": "jpsi", "psi2s": "psi2s", "ups": "ups1s", "z": "z"}
KERN_STATE = {"jpsi": "jpsi", "psi2s": "psi2s", "ups": "ups1s", "z": "z"}
N_OS = {"jpsi": 200, "psi2s": 200, "ups": 200, "z": 50}
CAP = {"jpsi": 3000, "psi2s": 3000, "ups": 3000, "z": 12000}
FIT_REGION = {"jpsi": "jpsi", "psi2s": "psi2s", "ups": "ups", "z": "z"}
MASS = {"jpsi": 3.0969, "psi2s": 3.686097, "ups": 9.4603, "z": 91.1876}
M_MU = 0.1056583755
UPS_MASS = {"1S": 9.4603, "2S": 10.02326, "3S": 10.3552}
UPS_RATIO = {"2S": 1.01286, "3S": 1.02011}
Z_LABELS = ["e0_p4", "e1_p3", "e1_p4", "e2_p3", "e2_p4", "e3_p4"]
Z_EXCLUDED = {"e0_p3": "W2/V3 aggregated set excludes it (set7)",
              "e3_p3": "V3 unusable"}
ESTIMATORS = ("M0", "M1", "M2")


# --------------------------------------------------------------------------- #
# utilities
# --------------------------------------------------------------------------- #
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(doc, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1, allow_nan=True)


def truth_labels(region):
    root = os.path.join(r"D:\otus_program_data\otus_fastsim\truth", "embed_v1", TRUTH_SUB[region])
    return sorted(f[:-len("__nominal.npz")] for f in os.listdir(root)
                  if f.endswith("__nominal.npz"))


def truth_path(region, label):
    return os.path.join(r"D:\otus_program_data\otus_fastsim\truth", "embed_v1", TRUTH_SUB[region],
                        label + "__nominal.npz")


def load_truth(region, label, cap):
    """All truth pairs of one cell, deterministically capped by key order."""
    d = np.load(truth_path(region, label))
    n_total = int(d["pt1"].size)
    ids = (d["shard"].astype(np.int64) * 10 ** 15
           + d["row"].astype(np.int64) * 10 ** 6
           + d["event_id"].astype(np.int64))
    keys = event_key(ids)
    w = (d["weight"].astype(np.float64) if "weight" in d.files
         else np.ones(n_total))
    keep = np.arange(n_total)
    if n_total > cap:
        keep = np.argsort(keys, kind="stable")[:cap]
    out = {k: d[k][keep].astype(np.float64) for k in
           ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "q2")}
    out["weight"] = w[keep]
    out["keys"] = keys[keep]
    if "m0" in d.files:
        out["m0"] = d["m0"][keep].astype(np.float64)
    return out, n_total, int(keep.size)


def draw_entries(kern, kern_fb, onia_pt, keys, s=0.0):
    ent, nfb = kc.sample_entries_keyed(kern, onia_pt, keys, 0,
                                       purpose="kernel", s=s, dtheta=True,
                                       fallback=kern_fb)
    return ent, int(nfb)


def region_centres(region):
    return Y6.region_centres(region)


def chain_centres(region):
    """Bin centres of the full chain window (ups keeps 2500 bins, unlike the 760-bin fit slice)."""
    lo, hi, bw = anchorfit.WINDOWS[FIT_REGION[region]]
    n = int(round((hi - lo) / bw))
    return lo + (np.arange(n) + 0.5) * bw


def bin_width(region):
    lo, hi, bw = anchorfit.WINDOWS["ups1s" if region == "ups" else region]
    return float(bw)


# --------------------------------------------------------------------------- #
# chain runners
# --------------------------------------------------------------------------- #
def chain_cell(region, tr, model, kern, kern_fb, n_os, comp_mass=None,
               comp_s=0.0):
    """One keyed chain for one truth subset; returns (hist20, var20, diag)."""
    fit_region = FIT_REGION[region]
    edges = LON.window_edges(fit_region)
    acc = Y6.LightAcc(edges)
    if comp_mass is None:
        onia_pt = np.hypot(tr["pt1"] * np.cos(tr["phi1"]) + tr["pt2"] * np.cos(tr["phi2"]),
                           tr["pt1"] * np.sin(tr["phi1"]) + tr["pt2"] * np.sin(tr["phi2"]))
        ent, nfb = draw_entries(kern, kern_fb, onia_pt, tr["keys"], s=comp_s)
        kwargs = dict(pt1=tr["pt1"], eta1=tr["eta1"], phi1=tr["phi1"],
                      pt2=tr["pt2"], eta2=tr["eta2"], phi2=tr["phi2"],
                      mass=(tr["m0"] if region == "z" else MASS[region]))
        oopt = onia_pt
    else:
        mu1, mu2 = rebuild_at_mass_4vec(
            tr["pt1"], tr["eta1"], tr["phi1"], tr["pt2"], tr["eta2"], tr["phi2"],
            comp_mass)
        onia_pt = np.hypot(mu1["px"] + mu2["px"], mu1["py"] + mu2["py"])
        ent, nfb = draw_entries(kern, kern_fb, onia_pt, tr["keys"], s=comp_s)
        kwargs = dict(mu1=mu1, mu2=mu2)
        oopt = onia_pt
    _, diag = kc.run_chain(q1=tr["q1"], q2=tr["q2"], weight=tr["weight"],
                           keys=tr["keys"], region=fit_region, n_os=n_os,
                           model=model, acc=acc, chunk=20000,
                           onia_pt=oopt,
                           kernel={"mode": "world", "entries": ent,
                                   "apply": kern.apply_entries}, **kwargs)
    hist, var = acc.hist2d()
    diag["n_fallback_bin"] = int(diag.get("n_fallback_bin", 0)) + nfb
    return hist, var, diag


# --------------------------------------------------------------------------- #
# data anchor tables
# --------------------------------------------------------------------------- #
def data_jpsi(region, label, v2):
    c = v2["data_tables"][region]["cells"][label]
    nom = c["nominal"]
    p, e = nom["params"], nom["errors"]
    return {"mu": float(p["mu"]), "sigma": float(p["sigma"]),
            "mu_err": float(e["mu"]), "sigma_err": float(e["sigma"]),
            "b0": float(p["b0"]), "b1": float(p.get("b1", 0.0)),
            "b2": float(p.get("b2", 0.0)),
            "yield": float(nom["yields"]["signal"]),
            "chi2_ndf": nom.get("chi2_ndf"), "usable": bool(c.get("usable"))}


def data_ups(label, u4):
    c = u4["cells"]["ups1s"][label]["nominal"]
    p, e = c["params"], c["errors"]
    return {"mu": float(p["mu_1S"]), "sigma": float(p["sigma_1S"]),
            "mu_err": float(e["mu_1S"]), "sigma_err": float(e["sigma_1S"]),
            "b0": float(p["b0"]), "b1": float(p.get("b1", 0.0)),
            "b2": float(p.get("b2", 0.0)),
            "yields": {k: float(c["yields"][k]) for k in ("1S", "2S", "3S")},
            "chi2_ndf": c.get("chi2_ndf")}


def data_z(label, v3, u4):
    row = next((r for r in v3["cells"] if r["label"] == label), None)
    if row is None:
        return None
    nom = u4["cells"][label]["nominal"]
    p = nom["params"]
    return {"mu": float(row["mu_MeV"]) / 1e3,
            "sigma": float(row["sigma_MeV"]) / 1e3,
            "mu_err": float(row["mu_err_scaled_MeV"]) / 1e3,
            "sigma_err": float(row["sigma_err_scaled_MeV"]) / 1e3,
            "b0": float(p["b0"]),
            "L": float(p["L"]) if "L" in p else float(p.get("b1")),
            "yield": float(nom["yields"]["signal"]),
            "chi2_ndf": row.get("chi2_ndf"),
            "usable": bool(row.get("usable"))}


def bkg_curve(region, x, cell):
    delta = x - np.mean(x)
    if region == "z":
        return cell["b0"] * np.exp(-delta / max(cell["L"], 1e-6))
    return cell["b0"] + cell["b1"] * delta + cell["b2"] * delta * delta


# --------------------------------------------------------------------------- #
# fits
# --------------------------------------------------------------------------- #
def fit_pred_m0(region, counts, var, alpha, nn):
    if region == "ups":
        return anchorfit.multi_start(
            anchorfit.fit_upsilon_joint, counts, alpha=alpha, n=nn,
            sumw2=var, sigma0s=(0.05, 0.10, 0.20, 0.30))
    return Y6.fit_m0_sim(region, counts, var, alpha, nn)


def pred_rec(region, res):
    errs = np.asarray(res.errors, dtype=np.float64)
    idx_mu, idx_sg = (3, 4) if region == "ups" else (1, 2)
    def fin(v):
        return None if not np.isfinite(v) else float(v)
    return {"mu": float(res.params[idx_mu]), "sigma": float(res.params[idx_sg]),
            "mu_err": fin(errs[idx_mu]), "sigma_err": fin(errs[idx_sg]),
            "chi2_ndf": float(res.chi2_ndf),
            "converged": bool(res.converged),
            "names": list(res.names),
            "params": [float(v) for v in res.params],
            "fit": "ups_joint" if region == "ups" else
                   ("voigt_exp" if region == "z" else "cb_quadratic")}


def data_m0_rec(region, cell):
    return {"mu": float(cell["mu"]), "sigma": float(cell["sigma"]),
            "mu_err": float(cell["mu_err"]), "sigma_err": float(cell["sigma_err"]),
            "chi2_ndf": cell.get("chi2_ndf"), "source": "anchor table"}


def m12_result(region, counts, var, mu0, sigma0, which, sim):
    hh, vv = Y6.m12_arrays(region, counts, var)
    res = Y6.m12_fit(region, hh, vv, mu0, sigma0, which, sim=sim)
    rec = Y6._fit_result_dict(res, which)
    scale = max(1.0, float(np.sqrt(res.chi2_ndf))) if np.isfinite(res.chi2_ndf) else 1.0
    rec["v3_scale"] = float(scale)
    if rec.get("mu_err") is not None:
        rec["mu_err_scaled"] = rec["mu_err"] * scale
    if rec.get("sigma_err") is not None:
        rec["sigma_err_scaled"] = rec["sigma_err"] * scale
    return rec


def rel_block(pred, data, data_scale=1.0):
    pm, ps = pred["mu"], pred["sigma"]
    pme, pse = pred.get("mu_err"), pred.get("sigma_err")
    dm, ds = data["mu"], data["sigma"]
    dme = data.get("mu_err")
    dse = data.get("sigma_err")
    out = {"pred_mu": pm, "pred_sigma": ps, "data_mu": dm, "data_sigma": ds,
           "data_error_scale": float(data_scale)}
    if dme is not None:
        dme = dme * data_scale
    if dse is not None:
        dse = dse * data_scale
    out["data_mu_err_scaled"] = dme
    out["data_sigma_err_scaled"] = dse
    out["rel_mu_pct"] = 100.0 * (pm - dm) / dm
    out["rel_sigma_pct"] = 100.0 * (ps - ds) / ds
    if pme is not None and dme is not None:
        out["rel_mu_err_pct"] = 100.0 * float(np.hypot(pme / dm, pm * dme / dm ** 2))
    if pse is not None and dse is not None:
        out["rel_sigma_err_pct"] = 100.0 * float(np.hypot(pse / ds, ps * dse / ds ** 2))
    return out


def fit_window_for(region, mu0, sigma0, which):
    win = Y6.region_window(region)
    if region == "z" and which == "M1":
        lo, hi = 86.0, 96.0
    elif which == "M1":
        lo, hi = mu0 - 1.5 * sigma0, mu0 + 1.5 * sigma0
    else:
        lo, hi = mu0 - 0.5 * sigma0, mu0 + 3.0 * sigma0
    return [float(max(lo, win[0])), float(min(hi, win[1]))]


# --------------------------------------------------------------------------- #
# one region
# --------------------------------------------------------------------------- #
def run_region(region, cells_filter, cap, n_os, args, inputs_sha):
    t_region = time.time()
    labels_all = truth_labels(region)
    if region == "z":
        labels = [c for c in Z_LABELS if c in labels_all]
    else:
        labels = labels_all
    if cells_filter:
        labels = [c for c in labels if c in cells_filter]
    v2 = load_json(V2_ALPHA)
    u4 = load_json(U4)
    v3 = load_json(V3_Z)
    alpha = nn = None
    if region in ("jpsi", "psi2s"):
        _s, alpha, nn = LON.load_sigmas(region)
    elif region == "ups":
        alpha, nn = Y6.ALPHA_UPS
    else:
        alpha, nn = 1.0, 1.0
    model = load_b0()
    kpath = KERN_V2 if region == "z" else KERN_V1
    kern = FsrKernel.load(kpath, state=KERN_STATE[region], variant="nominal")
    kern_fb = FsrKernel.load(kpath, state=KERN_STATE[region], variant="single")
    dh = np.load(DATA_HIST)
    data_hist = dh["hist_" + region]
    data_hist_20 = np.zeros((cellgrid.N_CELLS, data_hist.shape[1]))
    data_hist_20[:] = data_hist
    nb = data_hist.shape[1]
    bw = bin_width(region)
    x = chain_centres(region)
    if len(x) != nb:
        raise SystemExit("%s: centres %d != data bins %d" % (region, len(x), nb))

    cell_ids = [LON._label_cell(lab) for lab in labels]
    merged_hist = np.zeros(nb)
    merged_var = np.zeros(nb)
    merged_bkg = np.zeros(nb)
    merged_data = np.zeros(nb)
    per_cell = {}
    comp_names = ("1S", "2S", "3S") if region == "ups" else ("signal",)
    n_used = 0
    for label, cid in zip(labels, cell_ids):
        t_cell = time.time()
        if region in ("jpsi", "psi2s"):
            cell = data_jpsi(region, label, v2)
            if not cell["usable"]:
                print("[%s] %s unusable in V2, skipped" % (region, label), flush=True)
                continue
        elif region == "ups":
            cell = data_ups(label, u4)
        else:
            cell = data_z(label, v3, u4)
            if cell is None or not cell["usable"]:
                print("[%s] %s unusable, skipped" % (region, label), flush=True)
                continue
        tr, n_total, n_keep = load_truth(region, label, cap)
        sig_sum = np.zeros(nb)
        var_sum = np.zeros(nb)
        comps = {}
        n_entries_tot = 0
        n_fb_tot = 0
        if region == "ups":
            for comp in comp_names:
                h20, v20, diag = chain_cell(
                    region, tr, model, kern, kern_fb, n_os,
                    comp_mass=UPS_MASS[comp],
                    comp_s=UPS_RATIO[comp] - 1.0 if comp != "1S" else 0.0)
                counts = h20[cid]
                total = float(counts.sum())
                target = cell["yields"][comp] / bw
                scale = target / total if total else 0.0
                sig_sum += counts * scale
                var_sum += v20[cid] * scale * scale
                comps[comp] = {"target_counts": float(target),
                               "hist_total": total, "scale": float(scale),
                               "n_entries": int(diag["n_entries"]),
                               "n_fallback": int(diag["n_fallback_bin"])}
                n_entries_tot += int(diag["n_entries"])
                n_fb_tot += int(diag["n_fallback_bin"])
        else:
            h20, v20, diag = chain_cell(region, tr, model, kern, kern_fb, n_os)
            counts = h20[cid]
            total = float(counts.sum())
            target = cell["yield"] / bw
            scale = target / total if total else 0.0
            sig_sum = counts * scale
            var_sum = v20[cid] * scale * scale
            comps["signal"] = {"target_counts": float(target),
                               "hist_total": total, "scale": float(scale),
                               "n_entries": int(diag["n_entries"]),
                               "n_fallback": int(diag["n_fallback_bin"])}
            n_entries_tot = int(diag["n_entries"])
            n_fb_tot = int(diag["n_fallback_bin"])
        bkg = bkg_curve(region, x, cell)
        pred = sig_sum + bkg
        var_pred = var_sum + np.maximum(bkg, 0.0)
        data_counts = data_hist_20[cid].astype(np.float64)

        f0 = pred_rec(region, fit_pred_m0(region, pred, var_pred, alpha, nn))
        d0 = data_m0_rec(region, cell)
        rec = {"n_truth_total": int(n_total), "n_truth_used": int(n_keep),
               "n_entries": int(n_entries_tot), "n_fallback": int(n_fb_tot),
               "components": comps,
               "data_yield_density": (float(cell["yield"]) if "yield" in cell
                                      else {k: float(cell["yields"][k]) for k in comp_names}),
               "pred_sum_window": float(pred.sum()),
               "data_sum_window": float(data_counts.sum()),
               "pred_over_data": (float(pred.sum() / data_counts.sum())
                                  if data_counts.sum() else None),
               "M0": rel_block(f0, d0), "M1": {}, "M2": {}}
        rec["M0"]["pred_fit"] = f0
        rec["M0"]["data_fit"] = d0
        for which in ("M1", "M2"):
            fp = m12_result(region, pred, var_pred, f0["mu"], f0["sigma"],
                            which, sim=True)
            fd = m12_result(region, data_counts, None, d0["mu"], d0["sigma"],
                            which, sim=False)
            dsc = fd["v3_scale"]
            d_scaled = {"mu": fd["mu"], "sigma": fd["sigma"],
                        "mu_err": fd.get("mu_err"), "sigma_err": fd.get("sigma_err")}
            rb = rel_block(fp, d_scaled, data_scale=dsc)
            rb["pred_fit"] = fp
            rb["data_fit"] = fd
            rb["window_pred"] = fit_window_for(region, f0["mu"], f0["sigma"], which)
            rb["window_data"] = fit_window_for(region, d0["mu"], d0["sigma"], which)
            rec[which] = rb
        rec["wall_s"] = round(time.time() - t_cell, 1)
        per_cell[label] = rec
        merged_hist += sig_sum
        merged_var += var_sum
        merged_bkg += bkg
        merged_data += data_counts
        n_used += 1
        print("[%s] %-6s truth %d/%d ent %d | pred/data %.4f | M0 mu %.5f sig %.5f rel %.4f/%.4f (%.1f s)"
              % (region, label, n_keep, n_total, n_entries_tot,
                 rec["pred_over_data"], rec["M0"]["pred_mu"], rec["M0"]["pred_sigma"],
                 rec["M0"]["rel_mu_pct"], rec["M0"]["rel_sigma_pct"],
                 rec["wall_s"]), flush=True)

    merged_pred = merged_hist + merged_bkg
    merged_var_pred = merged_var + np.maximum(merged_bkg, 0.0)
    f0 = pred_rec(region, fit_pred_m0(region, merged_pred, merged_var_pred, alpha, nn))
    d0 = {"mu": None, "sigma": None, "mu_err": None, "sigma_err": None,
          "chi2_ndf": None, "source": "inverse-variance of cell anchor values"}
    if per_cell:
        mus = np.array([per_cell[l]["M0"]["data_mu"] for l in per_cell])
        sgs = np.array([per_cell[l]["M0"]["data_sigma"] for l in per_cell])
        mue = np.array([per_cell[l]["M0"]["data_mu_err_scaled"] for l in per_cell])
        sge = np.array([per_cell[l]["M0"]["data_sigma_err_scaled"] for l in per_cell])
        if np.all(np.isfinite(mue)) and np.all(mue > 0):
            w = 1.0 / mue ** 2
            d0["mu"] = float(np.sum(w * mus) / np.sum(w))
            d0["mu_err"] = float(1.0 / np.sqrt(np.sum(w)))
        if np.all(np.isfinite(sge)) and np.all(sge > 0):
            w = 1.0 / sge ** 2
            d0["sigma"] = float(np.sum(w * sgs) / np.sum(w))
            d0["sigma_err"] = float(1.0 / np.sqrt(np.sum(w)))
    merged = {"n_cells": int(n_used),
              "pred_sum_window": float(merged_pred.sum()),
              "data_sum_window": float(merged_data.sum()),
              "pred_over_data": (float(merged_pred.sum() / merged_data.sum())
                                 if merged_data.sum() else None),
              "M0": rel_block(f0, d0), "M1": {}, "M2": {}}
    merged["M0"]["pred_fit"] = f0
    merged["M0"]["data_fit"] = d0
    if per_cell:
        for which in ("M1", "M2"):
            fp = m12_result(region, merged_pred, merged_var_pred, f0["mu"], f0["sigma"],
                            which, sim=True)
            fd = m12_result(region, merged_data, None, d0["mu"], d0["sigma"],
                            which, sim=False)
            dsc = fd["v3_scale"]
            d_scaled = {"mu": fd["mu"], "sigma": fd["sigma"],
                        "mu_err": fd.get("mu_err"), "sigma_err": fd.get("sigma_err")}
            rb = rel_block(fp, d_scaled, data_scale=dsc)
            rb["pred_fit"] = fp
            rb["data_fit"] = fd
            rb["window_pred"] = fit_window_for(region, f0["mu"], f0["sigma"], which)
            rb["window_data"] = fit_window_for(region, d0["mu"], d0["sigma"], which)
            merged[which] = rb

    summary = {}
    for est in ESTIMATORS:
        rel_mu = [per_cell[l][est]["rel_mu_pct"] for l in per_cell
                  if per_cell[l][est].get("rel_mu_pct") is not None]
        rel_sg = [per_cell[l][est]["rel_sigma_pct"] for l in per_cell
                  if per_cell[l][est].get("rel_sigma_pct") is not None]
        summary[est] = {
            "n_cells": len(rel_mu),
            "rel_mu_pct_mean": (float(np.mean(rel_mu)) if rel_mu else None),
            "rel_mu_pct_min": (float(np.min(rel_mu)) if rel_mu else None),
            "rel_mu_pct_max": (float(np.max(rel_mu)) if rel_mu else None),
            "rel_sigma_pct_mean": (float(np.mean(rel_sg)) if rel_sg else None),
            "rel_sigma_pct_min": (float(np.min(rel_sg)) if rel_sg else None),
            "rel_sigma_pct_max": (float(np.max(rel_sg)) if rel_sg else None),
            "merged_rel_mu_pct": merged[est].get("rel_mu_pct"),
            "merged_rel_sigma_pct": merged[est].get("rel_sigma_pct"),
            "merged_rel_mu_err_pct": merged[est].get("rel_mu_err_pct"),
            "merged_rel_sigma_err_pct": merged[est].get("rel_sigma_err_pct"),
        }
    out = {"labels": labels, "cell_ids": [int(c) for c in cell_ids],
           "n_os": int(n_os), "subsample": {
               "rule": "truth pairs sorted by event_key (sha256(key)-order) and the first cap kept; deterministic and permutation invariant",
               "cap_per_cell": int(cap),
               "note": "Z capped for memory; onia also capped for runtime, V8 used all pairs"},
           "fit_window": list(Y6.region_window(region)),
           "bin_width": float(bw),
           "components": list(comp_names),
           "per_cell": per_cell, "merged": merged, "summary": summary,
           "wall_s": round(time.time() - t_region, 1)}
    print("[%s] merged pred/data %.4f | M0 rel %.4f/%.4f | M1 %.4f/%.4f | M2 %.4f/%.4f"
          % (region, merged["pred_over_data"],
             merged["M0"]["rel_mu_pct"], merged["M0"]["rel_sigma_pct"],
             merged["M1"]["rel_mu_pct"], merged["M1"]["rel_sigma_pct"],
             merged["M2"]["rel_mu_pct"], merged["M2"]["rel_sigma_pct"]), flush=True)
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--regions", default="jpsi,psi2s,ups,z")
    ap.add_argument("--cells", default="")
    ap.add_argument("--cap", type=int, default=0)
    ap.add_argument("--n-os", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(VDIR, "Y7_uncorrected.json"))
    ap.add_argument("--skip-sha", action="store_true")
    args = ap.parse_args(argv)
    t0 = time.time()
    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    cells_filter = [c.strip() for c in args.cells.split(",") if c.strip()]
    doc = {"task": "T8a-r3", "step": "Y7", "driver": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_y7.py",
           "status": "running",
           "started_at_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "settings": {
               "chain": "otus_fastsim.closure.keyedchain.run_chain (keyed, R18)",
               "kernel_entry_mode": "one keyed kernel entry per truth pair (world mode)",
               "b0": "keyed normals purpose b0_mu1 / b0_mu2",
               "n_os": {r: (args.n_os or N_OS[r]) for r in regions},
               "caps_per_cell": {r: (args.cap or CAP[r]) for r in regions},
               "kernels": {"jpsi": "fsr_kernel_v1 state jpsi",
                           "psi2s": "fsr_kernel_v1 state psi2s",
                           "ups": "fsr_kernel_v1 state ups1s, 2S/3S scaled by r=1.01286/1.02011",
                           "z": "fsr_kernel_v2 state z"},
               "z_mass": "truth m0 (radiative draw, work/priors/fsr_v2/z_mass_table_v2.npz)",
               "normalisation": "per cell target = anchor yield density / bin width; fixed data-fit background added; same model fitted to data and prediction",
               "M0": {"jpsi/psi2s": "CB(alpha,n)+quadratic", "ups": "joint 1S+2S+3S CB model", "z": "Voigt(gamma=Gamma_Z/2)+exponential"},
               "M1": {"onia": "mu0+-1.5 sigma0", "z": "86-96 GeV", "model": "Gaussian (Voigt for Z)+linear background", "note": "report only"},
               "M2": {"window": "[mu0-0.5 sigma0, mu0+3 sigma0]", "model": "same as M1", "note": "report only"},
               "sideband_weights": "truth sideband pairs kept (negative weights) as in V8/W3",
               "mixtures": {"negative_weight_pairs": True}},
           "inputs_sha256": {}, "resonances": {}}
    doc["settings"]["mixtures"] = {"sideband_weights": "kept (V8/W3 convention)"}

    files = [DATA_HIST, V2_ALPHA, U4, V3_Z, KERN_V1, KERN_V2]
    sha = {}
    if args.skip_sha and os.path.exists(SHA_CACHE):
        sha = load_json(SHA_CACHE)
    else:
        for f in files:
            sha[os.path.relpath(f, P).replace("\\", "/")] = sha256(f)
        for region in regions:
            for lab in truth_labels(region):
                f = truth_path(region, lab)
                sha[os.path.relpath(f, P).replace("\\", "/")] = sha256(f)
        dump_json(sha, SHA_CACHE)
    doc["inputs_sha256"] = sha

    try:
        for region in regions:
            cap = args.cap or CAP[region]
            n_os = args.n_os or N_OS[region]
            Y6.wait_for_memory(6.0)
            print("[%s] start cap=%d n_os=%d free %.1f GB"
                  % (region, cap, n_os, Y6.free_commit_gb()), flush=True)
            doc["resonances"][region] = run_region(region, cells_filter, cap,
                                                   n_os, args, sha)
            doc["status"] = "running"
            dump_json(doc, args.out)
    except MemoryError as exc:
        doc["status"] = "memory_error"
        doc["error"] = repr(exc)
        dump_json(doc, args.out)
        raise
    doc["status"] = "done"
    doc["peak_working_set_mb"] = Y6.peak_mem_mb()
    doc["wall_s"] = round(time.time() - t0, 1)
    doc["finished_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    doc["output_sha256"] = None
    dump_json(doc, args.out)
    doc["output_sha256"] = sha256(args.out)
    dump_json(doc, args.out)
    print("wrote", args.out, "bytes", os.path.getsize(args.out))
    print("sha256", doc["output_sha256"])
    print("wall_s", doc["wall_s"], "peak_mb", doc["peak_working_set_mb"])
    for region in regions:
        s = doc["resonances"][region]["summary"]
        print("--", region, "M0 rel_mu %.4f rel_sigma %.4f | M1 %.4f/%.4f | M2 %.4f/%.4f"
              % (s["M0"]["merged_rel_mu_pct"], s["M0"]["merged_rel_sigma_pct"],
                 s["M1"]["merged_rel_mu_pct"], s["M1"]["merged_rel_sigma_pct"],
                 s["M2"]["merged_rel_mu_pct"], s["M2"]["merged_rel_sigma_pct"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
