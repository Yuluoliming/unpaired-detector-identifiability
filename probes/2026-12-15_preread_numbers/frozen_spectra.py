# -*- coding: utf-8 -*-
"""Spectra, half widths and transport distances behind figures 4, 5 and 6(b) of the preread, from the frozen solution
(FGDATA1, 2026-12-11) instead of the exploratory one of 2026-12-04.  CPU only; nothing is refitted except the spectrum
fits themselves, which are ni_fit.build / work unchanged (templates fixed: no shift, no stretch).

Inputs
  templates  gi_<line>_fgdata1_main_n2p0.npz  (frozen):  N    kernel + fields of the adopted solution
                                                          V1p  kernel + the twelve parameters kbase3 (the 12-03 fit)
             ni_<line>.npz                    (12-04):   B    the bare kernel, no field, no simulated phi map
             ni_truth_<line>.npz              (12-04):   T    the generated mass of the template's pairs (display only)
  data       the configurations of the formal G4: ni_data.npz (J/psi, psi(2S): moved to the decay point), gi_data.npz
             (Z, Upsilon: both muons with a global track); same-sign templates: all same-sign pairs
What the frozen run did not store: the variant B.  It does not depend on the fields.  Its pools, weights and kernel draws
  are those of the frozen templates (checked here: KP2), and for J/psi and psi(2S) it already carries the same pass weight,
  so nothing is approximate there.  For Z and the Upsilon lines the 12-04 file has no pass weight; it is put in per (cell,
  pair-pT bin) with the ratio N / Nnp of the frozen file (the same fields with and without the weight).  The size of what
  is left out is measured by leaving the factor out altogether.
Definitions, unchanged from 12-04 (plot_ni_truth.py, make_figures.py)
  half width   half of the central 68.27 percent interval inside the line's window; model: the line's own fitted
               contribution; data: opposite-sign pairs minus the fitted background of N minus the other lines of N
  W2^2         squared 1D Wasserstein-2 distance between the opposite-sign data and the fitted model (with its
               background), both normalised inside the window; floor: median over 100 Poisson replicas of the data

Known answers (written before the first run)
  KP0  the script run on the 12-04 inputs returns the numbers printed in the preread of 12 December: half widths of
       ni_truth_widths.json to 1e-9 GeV; W2^2 9.76 / 0.118, 9293 / 194, 5.31 / 0.137, 23.56 / 1.09 MeV^2 to the printed digit
  KP1  the fits of N give the central delta and s of studies/FGDATA1/S9_verdict.json (14 held-out cells that are judged)
       to 1e-9
  KP2  V0 and V1 of the frozen files equal those of 12-04 to 1e-6 of the largest bin, for every line
Predictions (before the first run; probability)
  PP1 (0.7)  with the frozen fields the J/psi half width is further from the data than on 12-04 (0.6 %): 0.8 to 1.2 % too
             narrow, because K went down from 0.078 to 0.073
  PP2 (0.6)  Upsilon(1S): closer than on 12-04 (0.9 %): below 0.8 %
  PP3 (0.7)  the kernel alone stays too narrow by 7 to 9 % (J/psi), 2.5 to 4 % (Z), 6.5 to 8.5 % (psi(2S)), 4 to 6 % (Upsilon(1S))
  PP4 (0.8)  leaving the pass-weight factor out of B moves no half width by more than 0.2 %
usage: CUDA_VISIBLE_DEVICES=-1 python -B frozen_spectra.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROBES = os.path.join(ROOT, "probes")
INTERP = os.path.join(PROBES, "2026-12-09_global_track_rule", "interp")
NI_DIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
NEW = "D:/otus_program_data/probe_cache/global_track_rule_2026-12-09"
OLD = "D:/otus_program_data/probe_cache/network_interpolation_2026-12-04"
sys.path.insert(0, NI_DIR)
sys.stdout.reconfigure(encoding="utf-8")
import ni_fit as NF  # noqa: E402

H, HF = NF.H, NF.HF
ONIA, ZC = (2, 3, 7, 8, 12, 13, 17, 18), (4, 8, 9, 13, 14)
LINES = {"Jpsi": ["Jpsi"], "Z": ["Z"], "psi2S": ["psi2S"], "Ups": ["Y1S", "Y2S", "Y3S"]}
WL = {"Jpsi": "Jpsi", "Z": "Z", "psi2S": "psi2S", "Ups": "Y1S"}
REGS = ("Jpsi", "Z", "psi2S", "Ups")
cells_of = lambda reg: ZC if reg == "Z" else ONIA


def npz(d, name):
    z = np.load(os.path.join(d, name))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)].astype(np.float64) for v in z["variants"]}}


def rebin(a, k=5):
    return a.reshape(a.shape[:-1] + (-1, k)).sum(axis=-1)


def s68(h, edges):
    cdf = np.maximum.accumulate(np.concatenate([[0.0], np.cumsum(h)]) / h.sum())
    q = np.interp([0.158655, 0.841345], cdf, edges)
    return 0.5 * float(q[1] - q[0])


U = (np.arange(10000) + 0.5) / 10000.0


def w2sq(p, q, edges):
    p, q = np.maximum(p, 0.0), np.maximum(q, 0.0)
    p, q = p / p.sum(), q / q.sum()
    return float(np.mean((np.interp(U, np.r_[0.0, np.cumsum(p)], edges) - np.interp(U, np.r_[0.0, np.cumsum(q)], edges)) ** 2)) * 1e6


def models(which):
    """{region: {line: model}} with the variants B, B_raw, N, T12 (the twelve parameters)."""
    out, ka = {}, {}
    for reg in REGS:
        for l in LINES[reg]:
            o = npz(OLD, "ni_%s.npz" % l)
            if which == "old":
                v = "V1p" if "V1p" in o["h"] else "V1"
                out[l] = {"cells": o["cells"], "h": {"B": o["h"]["B"], "N": o["h"]["N"], "T12": o["h"][v]}}
                continue
            n = npz(NEW, "gi_%s_fgdata1_main_n2p0.npz" % l)
            assert n["cells"] == o["cells"]
            ka[l] = {v: float(max(np.abs(n["h"][v][k] - o["h"][v][k]).max() / o["h"][v][k].max() for k in (0, 1))) for v in ("V0", "V1")}
            B = o["h"]["B"].copy()
            if "Nnp" in n["h"]:
                a, b = n["h"]["N"][0].sum(axis=-1), n["h"]["Nnp"][0].sum(axis=-1)
                f = np.where(b > 0, a / np.where(b > 0, b, 1.0), 1.0)
                B = np.stack([B[0] * f[..., None], B[1] * (f ** 2)[..., None]])
            out[l] = {"cells": n["cells"], "h": {"B": B, "B_raw": o["h"]["B"], "N": n["h"]["N"], "T12": n["h"]["V1p"]}}
    return out, ka


def run(which):
    D, G = dict(np.load(os.path.join(NI_DIR, "ni_data.npz"))), dict(np.load(os.path.join(INTERP, "gi_data.npz")))
    D0 = dict(np.load(os.path.join(NF.HO, "ho_data.npz")))
    M, ka = models(which)
    dat = {"Jpsi": (D["Jpsi_os"], D["Jpsi_ss_all"]), "psi2S": (D["psi2S_os"], D["psi2S_ss_all"])}
    if which == "old":
        dat.update({"Z": (D0["Z_os"], D0["Z_ss"]), "Ups": (D0["Ups_os"], D0["Ups_ss"])})
    else:
        dat.update({"Z": (G["Z_os_glob"], G["Z_ss_all"]), "Ups": (G["Ups_os_glob"], G["Ups_ss_all"])})
    tasks, built = [], {}
    main = ["B", "N"] + (["B_raw"] if which == "new" else [])
    for reg in REGS:
        u = reg == "Ups"
        for conf, vs, ref in (("main", main, "N"), ("twelve", ["T12"], "T12")):
            b = NF.build(reg, vs, u, ref if u else None, *dat[reg], M)
            built[(reg, conf)] = b
            for c, d in b["cells"].items():
                tasks.append(("%s|%s" % (reg, conf), c, d["os"], d["ss"], b["fe"], d["T"], d["T2"], d["poles"], b["de"], b["x"]))
    got = {}
    with ProcessPoolExecutor(int(os.environ.get("NI_WORKERS", "6"))) as ex:
        for name, c, out in ex.map(NF.work, tasks):
            got.setdefault(name, {})[int(c)] = out
    res, arr = {}, {}
    rng_rep, rng_w = np.random.default_rng(20261204), np.random.default_rng(20261211)
    for reg in REGS:
        b, cells, wl = built[(reg, "main")], cells_of(reg), LINES[reg].index(WL[reg])
        ed = b["de"]
        nb = ed.size - 1
        tr = {l: np.load(os.path.join(OLD, "ni_truth_%s.npz" % l)) for l in LINES[reg]}
        oldN = {l: npz(OLD, "ni_%s.npz" % l) for l in LINES[reg]}
        lo, hi = float(tr[WL[reg]]["micro_window"][0]), float(tr[WL[reg]]["micro_window"][1])
        s = {k: np.zeros(nb) for k in ("os", "bkg", "truth", "muB", "muN", "mu12", "lineB", "lineN", "line12", "other", "muB_raw", "lineB_raw")}
        for c in cells:
            g, g12 = got[reg + "|main"][c], got[reg + "|twelve"][c]
            s["os"] += b["cells"][c]["os"]
            s["bkg"] += g["N"][1]["bkg"]
            for v, gg, k in (("B", g, "B"), ("N", g, "N"), ("12", g12, "T12"), ("B_raw", g, "B_raw")):
                if k in gg:
                    s["mu" + v] += gg[k][1]["mu"]
                    s["line" + v] += gg[k][1]["lines"][wl]
            ln = g["N"][1]["lines"]
            s["other"] += ln.sum(axis=0) - ln[wl]
            for li, l in enumerate(LINES[reg]):
                fw = np.array(b["cells"][c]["fw"][l], dtype=float)
                it, io = [int(x) for x in tr[l]["cells"]].index(c), oldN[l]["cells"].index(c)
                s["truth"] += ln[li].sum() * rebin((tr[l]["T"][0][it] * fw[:, None]).sum(axis=0)) / (oldN[l]["h"]["N"][0][io] * fw[:, None]).sum()
        xc = 0.5 * (ed[1:] + ed[:-1])
        k = (xc >= lo) & (xc < hi)
        ek = np.r_[ed[:-1][k], ed[1:][k][-1]]
        sig = s["os"] - s["bkg"] - s["other"]
        rep = [s68((rng_rep.poisson(s["os"]) - s["bkg"] - s["other"])[k], ek) for _ in range(300)]
        wd = s68(sig[k], ek)
        r = {"window_GeV": [lo, hi], "half_width_GeV": {"data_minus_background": wd, "data_error": float(np.std(rep))}, "half_width_model_over_data_minus_1": {}, "W2sq_MeV2": {}}
        names = [("kernel_alone", "B"), ("twelve_parameters", "12"), ("fields", "N")] + ([("kernel_alone_without_the_pass_factor", "B_raw")] if which == "new" else [])
        for n, v in names:
            r["half_width_GeV"][n] = s68(s["line" + v][k], ek)
            r["half_width_model_over_data_minus_1"][n] = r["half_width_GeV"][n] / wd - 1.0
            r["W2sq_MeV2"][n] = w2sq(s["os"][k], s["mu" + v][k], ek)
        r["W2sq_MeV2"]["poisson_floor_median"] = float(np.median([w2sq(s["os"][k], rng_w.poisson(s["os"][k]).astype(float), ek) for _ in range(100)]))
        r["W2sq_ratio_kernel_over_fields"] = r["W2sq_MeV2"]["kernel_alone"] / r["W2sq_MeV2"]["fields"]
        r["W2sq_ratio_twelve_over_fields"] = r["W2sq_MeV2"]["twelve_parameters"] / r["W2sq_MeV2"]["fields"]
        rat = {n: s["os"][k] / s["mu" + v][k] for n, v in names}
        r["data_over_model_in_window"] = {n: [float(x.min()), float(x.max())] for n, x in rat.items()}
        full = {n: s["os"] / s["mu" + v] for n, v in names}
        r["data_over_model_in_the_whole_panel"] = {n: [float(x.min()), float(x.max())] for n, x in full.items()}
        cf = {c: got[reg + "|main"][c]["N"][0] for c in cells}
        r["fits_of_N"] = {str(c): {q: cf[c][q] for q in ("delta1e4", "err_delta1e4", "s", "err_s", "fixed_chi2", "fixed_ndf")} for c in cells}
        r["fixed_chi2_sum"] = {n: [float(sum(got[reg + ("|twelve" if v == "12" else "|main")][c]["T12" if v == "12" else v][0]["fixed_chi2"] for c in cells)),
                                   int(sum(got[reg + ("|twelve" if v == "12" else "|main")][c]["T12" if v == "12" else v][0]["fixed_ndf"] for c in cells))] for n, v in names}
        # mean of the peak inside the window, in MeV, against the data (what is left after the fields)
        mean = lambda h: float((h[k] * xc[k]).sum() / h[k].sum())
        r["window_mean_model_minus_data_MeV"] = {n: 1e3 * (mean(s["line" + v]) - mean(sig)) for n, v in names}
        res[reg] = r
        arr[reg] = {"edges": ed, "window": np.array([lo, hi]), **{q: s[q] for q in ("os", "bkg", "truth", "muB", "muN", "mu12")}}
    return res, arr, ka


def main():
    old, _, _ = run("old")
    w0 = json.load(open(os.path.join(NI_DIR, "ni_truth_widths.json"), encoding="utf-8"))["widths_GeV"]
    nm = {"kernel_alone": "output_kernel_alone", "twelve_parameters": "output_kernel_twelve_parameters", "fields": "output_kernel_fields", "data_minus_background": "data_minus_background"}
    dw = max(abs(old[r]["half_width_GeV"][a] - w0[r][b]) for r in REGS for a, b in nm.items())
    printed = {"Jpsi": ("9.76", "0.118"), "Z": ("9293", "194"), "psi2S": ("5.31", "0.137"), "Ups": ("23.56", "1.09")}
    okw = {}
    for r, (a, b) in printed.items():
        f = lambda s, v: abs(v - float(s)) <= 0.5001 * 10.0 ** (-(len(s.split(".")[1]) if "." in s else 0))
        okw[r] = {"kernel_alone": old[r]["W2sq_MeV2"]["kernel_alone"], "fields": old[r]["W2sq_MeV2"]["fields"], "printed": [a, b], "pass": bool(f(a, old[r]["W2sq_MeV2"]["kernel_alone"]) and f(b, old[r]["W2sq_MeV2"]["fields"]))}
    new, arr, ka = run("new")
    v = json.load(open(os.path.join(ROOT, "studies", "FGDATA1", "S9_verdict.json"), encoding="utf-8"))
    d1, n1 = 0.0, 0
    for t in v["tests"]:
        if len(t["cells"]) == 1:
            reg = "psi2S" if t["configuration"].startswith("psi2S") else "Ups"
            q = "delta1e4" if t["quantity"] == "delta" else "s"
            d1, n1 = max(d1, abs(new[reg]["fits_of_N"][str(t["cells"][0])][q] - t["value"])), n1 + 1
    out = {"label": "numbers of figures 4, 5, 6(b) of the preread from the frozen FGDATA1 templates", "date": "2026-12-15",
           "known_answers": {"KP0": {"half_widths_largest_difference_GeV": dw, "W2sq": okw, "pass": bool(dw < 1e-9 and all(x["pass"] for x in okw.values()))},
                             "KP1": {"numbers": n1, "largest_difference": d1, "pass": bool(d1 < 1e-9 and n1 == 28)},
                             "KP2": {"largest_relative_difference": ka, "pass": bool(max(max(x.values()) for x in ka.values()) < 1e-6)}},
           "frozen": new, "exploratory_2026-12-04": old}
    json.dump(out, open(os.path.join(HERE, "frozen_spectra.json"), "w", encoding="utf-8"), indent=1)
    np.savez_compressed(os.path.join(HERE, "frozen_spectra.npz"), **{"%s|%s" % (r, k): a for r in arr for k, a in arr[r].items()})
    print(json.dumps({k: x["pass"] for k, x in out["known_answers"].items()}), "KP0 widths", dw, "KP1", n1, d1)
    for lab, R in (("12-04 ", old), ("frozen", new)):
        for r in REGS:
            x = R[r]
            print(lab, "%-6s" % r, "half width data %.5f +- %.5f" % (x["half_width_GeV"]["data_minus_background"], x["half_width_GeV"]["data_error"]),
                  " ".join("%s %.5f (%+.2f%%)" % (n[:12], x["half_width_GeV"][n], 100 * q) for n, q in x["half_width_model_over_data_minus_1"].items()))
            print("        W2^2", " ".join("%s %.4g" % (n[:12], q) for n, q in x["W2sq_MeV2"].items()), "ratio %.1f, 12p/fields %.2f" % (x["W2sq_ratio_kernel_over_fields"], x["W2sq_ratio_twelve_over_fields"]))
            print("        data/model in window", {n[:12]: [round(a, 3) for a in q] for n, q in x["data_over_model_in_window"].items()}, "whole", {n[:12]: [round(a, 3) for a in q] for n, q in x["data_over_model_in_the_whole_panel"].items()})
            print("        mean of the line, model - data [MeV]", {n[:12]: round(q, 3) for n, q in x["window_mean_model_minus_data_MeV"].items()}, "fixed chi2", {n[:12]: [round(q[0], 1), q[1]] for n, q in x["fixed_chi2_sum"].items()})


if __name__ == "__main__":
    main()
