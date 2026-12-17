# -*- coding: utf-8 -*-
"""T8a-r V8: uncorrected B0 prediction vs data anchors (no fits to data).

Reads the per-cell prediction histograms written by code/t8a_r_v8_chain.py
(signal only, weighted, sideband-subtracted) and builds, for every cell,

  pred+bkg : signal normalised to the data-fitted signal yield of that cell,
             plus the data-fitted background function with its parameters fixed
  pred     : the same signal without the data background
  nofsr    : pred+bkg built from the no-FSR chain

then fits each with the same model used on data (Pearson statistic, V4) and
compares the peak position and width with the data anchor table.  No parameter
is fitted on the data here: the data side is read from the V2/U4/V3 tables.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors import fit as fitmod
from otus_fastsim.anchors.fit import WINDOWS

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WINDOW = {"jpsi": WINDOWS["jpsi"], "psi2s": WINDOWS["psi2s"],
          "ups1s": WINDOWS["ups"], "z": WINDOWS["z"]}
UPS_SLICE = (9.10, 9.86)
ALPHA_N = {}


def _p(res, name, errors=False):
    values = res.errors if errors else res.params
    if isinstance(values, dict):
        return float(values[name])
    names = list(res.names)
    return float(np.asarray(values)[names.index(name)])


def _f(x):
    return float("nan") if x is None else float(x)


def load_v2(region, path):
    payload = json.load(open(path, encoding="utf-8"))
    st = payload["states"][region]["final"]
    ALPHA_N[region] = (float(st["alpha"]), float(st["n"]))
    out = {}
    for label, c in payload["data_tables"][region]["cells"].items():
        nm = c["nominal"]
        p = nm["params"]; e = nm["errors"]
        out[label] = {"ieta": c["ieta"], "ipt": c["ipt"],
                      "usable": bool(c.get("usable", True)),
                      "note": c.get("usable_note", ""),
                      "mu": float(p["mu"]), "sigma": float(p["sigma"]),
                      "mu_err": _f(e.get("mu")), "sigma_err": _f(e.get("sigma")),
                      "b0": float(p["b0"]), "b1": float(p["b1"]), "b2": float(p["b2"]),
                      "yield": float(nm["yields"]["signal"]),
                      "chi2_ndf": float(nm.get("chi2_ndf", float("nan")))}
    return out


def load_ups(path):
    payload = json.load(open(path, encoding="utf-8"))
    cells = payload["cells"]["ups1s"]
    out = {}
    for label, c in cells.items():
        nm = c.get("nominal")
        if not isinstance(nm, dict) or "params" not in nm:
            continue
        p = nm["params"]; e = nm["errors"]
        mu = float(p["mu_1S"]); sg = float(p["sigma_1S"])
        me = _f(e.get("mu_1S")); se = _f(e.get("sigma_1S"))
        usable = bool(np.isfinite(me) and np.isfinite(se) and 0.01 < sg < 0.5 and abs(mu - 9.4603) < 0.1)
        out[label] = {"ieta": c["ieta"], "ipt": c["ipt"], "usable": usable,
                      "note": "" if usable else "sigma_1S unconstrained (ipt=1 cells)",
                      "mu": mu, "sigma": sg, "mu_err": me, "sigma_err": se,
                      "b0": float(p["b0"]), "b1": float(p["b1"]), "b2": float(p["b2"]),
                      "yield": float(nm["yields"]["1S"]),
                      "chi2_ndf": float(nm.get("chi2_ndf", float("nan")))}
    return out


def load_z(path, u4path):
    payload = json.load(open(path, encoding="utf-8"))
    u4 = json.load(open(u4path, encoding="utf-8"))
    zcells = {k: v for k, v in u4["cells"].items() if isinstance(v, dict) and "nominal" in v}
    out = {}
    for c in payload["cells"]:
        label = c["label"]
        out[label] = {"ieta": c["ieta"], "ipt": c["ipt"],
                      "usable": bool(c["usable"]) and np.isfinite(float((zcells.get(c["label"], {}).get("nominal", {}).get("yields") or {}).get("signal", float("nan")))),
                      "note": c.get("unusable_reason", ""),
                      "mu": float(c["mu_MeV"]) / 1000.0,
                      "sigma": float(c["sigma_MeV"]) / 1000.0,
                      "mu_err": float(c["mu_err_scaled_MeV"]) / 1000.0,
                      "sigma_err": float(c["sigma_err_scaled_MeV"]) / 1000.0,
                      "chi2_ndf": float(c["chi2_ndf"])}
        nm = zcells.get(label, {}).get("nominal", {})
        u4c = nm.get("params", {})
        out[label]["b0"] = float(u4c.get("b0", float("nan")))
        # exponential background: params are [A, mu, sigma, b0, b1] with b1 the decay length
        out[label]["L"] = float(u4c.get("L", u4c.get("b1", float("nan"))))
        out[label]["yield"] = float((nm.get("yields") or {}).get("signal", float("nan")))
    return out


def cell_label(ieta, ipt):
    return "e%d_p%d" % (int(ieta), int(ipt))


def bkg_counts(cell, region, centres):
    lo, hi, _ = WINDOW[region]
    x0 = float(np.mean(centres))
    d = centres - x0
    if region == "z":
        L = cell.get("L", float("nan"))
        if not np.isfinite(L) or L <= 0.0:
            return None
        return cell["b0"] * np.exp(-d / L)
    return cell["b0"] + cell["b1"] * d + cell["b2"] * d * d


def fit_pred(region, counts, sumw2, cell):
    width = WINDOW[region][2]
    alpha, nn = ALPHA_N.get(region, (None, None))
    if region == "ups1s":
        lo, hi, bw = WINDOW["ups1s"]
        i0 = int(round((UPS_SLICE[0] - lo) / bw))
        i1 = int(round((UPS_SLICE[1] - lo) / bw))
        res = fitmod.fit_weighted_sim(counts[i0:i1], sumw2[i0:i1], "ups1s",
                                      alpha=ALPHA_UPS[0], n=ALPHA_UPS[1],
                                      background="quadratic", sigma0=cell["sigma"])
        return res
    if region == "z":
        return fitmod.fit_weighted_sim(counts, sumw2, "z", background="exponential",
                                       sigma0=cell["sigma"])
    return fitmod.fit_weighted_sim(counts, sumw2, region, alpha=alpha, n=nn,
                                   background="quadratic", sigma0=cell["sigma"])


ALPHA_UPS = (1.3818328211835402, 29.853843142828072)


def summarise(values):
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return None
    return {"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "n": int(v.size)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json")
    ap.add_argument("--u4", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json")
    ap.add_argument("--v3", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V3_z_errors.json")
    ap.add_argument("--hist-dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist")
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected.json")
    args = ap.parse_args()
    P = lambda p: os.path.join(PROJECT, p)

    tables = {"jpsi": load_v2("jpsi", P(args.v2)),
              "psi2s": load_v2("psi2s", P(args.v2)),
              "ups1s": load_ups(P(args.u4)),
              "z": load_z(P(args.v3), P(args.u4))}

    result = {"task": "T8a-r", "step": "V8", "estimator": "pearson (V4), simulation side",
              "normalisation": "signal scaled to the data-fitted signal yield of the cell; background = data fit function with its parameters fixed",
              "regions": {}, "notes": []}
    for region in ("jpsi", "psi2s", "ups1s", "z"):
        if region == "ups1s":
            alpha, nn = ALPHA_UPS
        else:
            alpha, nn = ALPHA_N.get(region, (None, None))
        lo, hi, bw = WINDOW[region]
        nb = int(round((hi - lo) / bw))
        edges = lo + bw * np.arange(nb + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        path_f = os.path.join(PROJECT, args.hist_dir, "%s_fsr_%s.npz" % (region, "v8"))
        path_n = os.path.join(PROJECT, args.hist_dir, "%s_nofsr_%s.npz" % (region, "v8"))
        if not (os.path.exists(path_f) and os.path.exists(path_n)):
            result["notes"].append("%s: prediction histogram missing, region skipped" % region)
            continue
        h = np.load(path_f)
        hn = np.load(path_n)
        hist = h["hist"]; var = h["sumw2"]; hist_n = hn["hist"]
        rows = {}
        for label, cell in tables[region].items():
            ij = cellgrid.cell_index(cell["ieta"], cell["ipt"])
            counts = hist[ij].copy(); vv = var[ij].copy()
            counts_n = hist_n[ij].copy()
            total = float(counts.sum())
            tgt = cell["yield"] / bw
            if not np.isfinite(total) or abs(total) < 1e-9:
                rows[label] = {"usable": False, "reason": "no prediction entries"}
                continue
            scale = tgt / total
            sig = counts * scale
            sig2 = vv * scale * scale
            sig_n = counts_n * scale
            bkg = bkg_counts(cell, region, centres)
            if bkg is None:
                bkg = np.zeros(nb)
                out_note = "no background parameters available"
            else:
                out_note = ""
            with_bkg = sig + bkg
            with_bkg2 = sig2 + np.maximum(bkg, 0.0)
            no_bkg = sig.copy()
            no_bkg2 = sig2.copy()
            nofsr = sig_n + bkg
            nofsr2 = sig2 + np.maximum(bkg, 0.0)
            out = {"usable": bool(cell["usable"]), "note": cell.get("note", "") + out_note,
                   "n_bins": nb, "pred_sum": float(total), "data_yield_counts": float(tgt)}
            for tag, (cc, vv2) in (("bkg", (with_bkg, with_bkg2)),
                                   ("nobkg", (no_bkg, no_bkg2)),
                                   ("nofsr", (nofsr, nofsr2))):
                try:
                    res = fit_pred(region, cc, vv2, cell)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    out[tag] = {"error": repr(exc), "traceback": traceback.format_exc()[-1200:]}
                    continue
                mu = _p(res, "mu"); sg = _p(res, "sigma")
                mu_e = _p(res, "mu", errors=True); sg_e = _p(res, "sigma", errors=True)
                out[tag] = {"mu": mu, "sigma": sg, "mu_err": mu_e, "sigma_err": sg_e,
                            "chi2_ndf": float(res.chi2_ndf), "objective": float(res.objective),
                            "converged": bool(res.converged),
                            "at_bound": {str(k): bool(v) for k, v in res.at_bound.items()}}
            dmu = cell["mu"]; dsg = cell["sigma"]
            rel = {}
            for tag in ("bkg", "nobkg", "nofsr"):
                if tag in out and "mu" in out[tag]:
                    rel[tag] = {"rel_mu_pct": 100.0 * (out[tag]["mu"] - dmu) / dmu,
                                "rel_sigma_pct": 100.0 * (out[tag]["sigma"] - dsg) / dsg}
            out["data"] = {"mu": dmu, "sigma": dsg, "mu_err": cell["mu_err"],
                            "sigma_err": cell["sigma_err"], "chi2_ndf": cell.get("chi2_ndf")}
            out["rel"] = rel
            rows[label] = out
        used = {k: v for k, v in rows.items() if v.get("usable") and "rel" in v}
        summary = {}
        for tag in ("bkg", "nobkg", "nofsr"):
            vals_mu = [v["rel"][tag]["rel_mu_pct"] for v in used.values() if tag in v["rel"]]
            vals_sg = [v["rel"][tag]["rel_sigma_pct"] for v in used.values() if tag in v["rel"]]
            summary[tag] = {"rel_mu_pct": summarise(vals_mu), "rel_sigma_pct": summarise(vals_sg)}
        fsin = []
        for v in used.values():
            if "nofsr" in v["rel"] and "bkg" in v["rel"]:
                fsin.append(100.0 * (v["bkg"]["sigma"] - v["nofsr"]["sigma"]) / v["nofsr"]["sigma"])
        result["regions"][region] = {"cells": rows, "n_used": len(used),
                                     "summary": summary,
                                     "fsr_sigma_effect_pct": summarise(fsin)}
    with open(P(args.out), "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, allow_nan=True)
    print(json.dumps({r: {"n_used": b["n_used"], "summary": b["summary"],
                          "fsr_sigma_effect_pct": b["fsr_sigma_effect_pct"]}
                      for r, b in result["regions"].items()}, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())