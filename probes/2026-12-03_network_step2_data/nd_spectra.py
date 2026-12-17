# -*- coding: utf-8 -*-
"""Mass spectra of the input, of the model's output and of the data (probe; GPU for seconds; no fit).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.  Data readings are not results.

Ziqing 2026-12-03: "what shape are our inputs and outputs; can you draw a comparison of the prior and the data".
"Prior" is read here in the sense of the original method: the truth-level sample the response model is applied to.
(The other reading, the prior on the fields, is plot_prior.py's second figure; it needs stored numbers only.)

Asks: what the three things look like in the one variable the rows are made of, the mass of the pair:
  input    the truth-level pairs of the model pools (generator, after radiation, before any detector)
  output   the same pairs after the kernel alone (zero fields), and after the kernel plus the fields of step two
           (the main run: window 2 sigma68, directions as stored; nd_step2_fields.npz "n2p0")
  data     opposite-sign pairs, the selection of nd_data.py (directions as stored)
Does: one pass over each pool with ns_step2.Chain2 (the chain the fit uses), histograms with the pair weights; one
pass over the data files with nd_data.parts.  No row selection: every pair of the pool, every selected data pair.
Normalisation and background, for display only (nothing here enters a fit):
  J/psi  the straight line through the two side bands of the group rows, [m0 - 0.26, m0 - 0.17) and
         [m0 + 0.17, m0 + 0.26), the same operation on data and on model.  The model is scaled so that (window
         count minus line) agrees with the data's in the hard window 2.95-3.25, and the figure shows
         scale x model + [line(data) - scale x line(model)].
  Z      background = 1.5 x same-sign pairs (the factor of the group rows); the model is scaled to
         (opposite - 1.5 x same) in 81-101 GeV, and the figure shows scale x model + 1.5 x same-sign.
Known answers (written before the run):
  KA1  the chain with the twelve-parameter layer at B and no map reproduces the cache's engine mass m_off: largest
       difference below 1e-9 GeV (Z) and 1e-10 GeV (J/psi).  (ns_step2's KS0, repeated because this script calls
       the chain itself.)
  KA2  pairs read equal nd_data.json's: 5,071,000 (Z, opposite sign), 112,304 (Z, same sign), 2,210,025 (J/psi,
       opposite sign).
  KA3  the J/psi side-band counts of the data equal nd_data.json's band_counts.
Written before the run (2026-12-03; probability):
  PS1 (0.85) J/psi, truth: more than 85 percent of the pool's weight lies within 3 MeV of 3.0969 GeV.
  PS2 (0.7)  J/psi, half width of the central 68.27 percent of the mass inside the frozen window: the kernel plus
             the fields is wider than the bare kernel by a factor between 1.05 and 1.15 (K is 0.08 to 0.13).
  PS3 (0.65) Z: the same factor is between 1.01 and 1.06 (the Z's width is mostly its line shape).
  PS4 (0.6)  data / (model with fields + background), 5 MeV and 0.5 GeV bins inside the frozen window: the largest
             departure from 1 is below 5 percent for the Z and above 5 percent for the J/psi (the tails).
usage: python -B nd_spectra.py -> nd_spectra.npz, nd_spectra.json
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_network_step2"))
os.environ.setdefault("NS_STAGE", "ka")
import ns_step2 as S2  # noqa: E402
import nd_data as DD  # noqa: E402

NJ, DEV, F64 = S2.NJ, S2.DEV, S2.F64
MMU = 0.1056583745
CHUNK = 1_000_000
# fine bins; the figure rebins them (J/psi: 10 -> 5 MeV; Z: 50 -> 0.5 GeV)
FINE = {"J": np.linspace(2.80, 3.40, 1201), "Z": np.linspace(76.0, 106.0, 3001)}
BAND, DBAND, UBAND = DD.BAND_J, DD.BAND_J[1] - DD.BAND_J[0], 0.5 * (DD.BAND_J[0] + DD.BAND_J[1])
KSS_Z = 1.5


def s68(h, edges, lo, hi):
    """Half the central 68.27 percent interval of a histogram restricted to [lo, hi)."""
    c = 0.5 * (edges[:-1] + edges[1:])
    k = (c >= lo) & (c < hi)
    cdf = np.cumsum(h[k])
    cdf = cdf / cdf[-1]
    q = np.interp([0.158655, 0.841345], cdf, edges[1:][k])
    return 0.5 * float(q[1] - q[0])


def band_window(m, w, m0, lo, hi):
    """Weighted counts in the low band, the high band and the hard window."""
    x = m - m0
    f = lambda sel: float(w[sel].sum()) if w is not None else float(np.count_nonzero(sel))
    return [f((x >= -BAND[1]) & (x < -BAND[0])), f((x >= BAND[0]) & (x < BAND[1])), f((m >= lo) & (m < hi))]


def line_integral(nl, nh, x1, x2):
    """Integral over [x1, x2] of the straight line through the two bands' densities."""
    dl, dh = nl / DBAND, nh / DBAND
    return 0.5 * (dl + dh) * (x2 - x1) + (dh - dl) / (2.0 * UBAND) * 0.5 * (x2 * x2 - x1 * x1)


def model_pass(res, x):
    cfg = NJ.RES[res]
    ch = S2.Chain2(cfg["cache"])
    z = np.load(cfg["cache"])
    g = {k: np.asarray(z[k], dtype=np.float64) for k in ("gpt_p", "gpt_n", "eg_p", "eg_n", "pg_p", "pg_n")}
    w = ch.w.cpu().numpy()
    e1 = np.sqrt(g["gpt_p"] ** 2 * np.cosh(g["eg_p"]) ** 2 + MMU ** 2)
    e2 = np.sqrt(g["gpt_n"] ** 2 * np.cosh(g["eg_n"]) ** 2 + MMU ** 2)
    m_truth = np.sqrt(np.maximum(2.0 * MMU ** 2 + 2.0 * (e1 * e2 - g["gpt_p"] * g["gpt_n"] * (np.cos(g["pg_p"] - g["pg_n"]) + np.sinh(g["eg_p"]) * np.sinh(g["eg_n"]))), 0.0))
    del g, e1, e2
    m_bare, m_fit = np.empty(ch.n), np.empty(ch.n)
    ka1 = 0.0
    with torch.no_grad():
        for a in range(0, ch.n, CHUNK):
            sl = slice(a, min(a + CHUNK, ch.n))
            m_bare[sl] = ch.mass(None, sl).cpu().numpy()
            m_fit[sl] = ch.mass(ch.gather(x, sl), sl).cpu().numpy()
            ka1 = max(ka1, float(torch.max(torch.abs(ch.mass(ch.truth(sl, with_map=False), sl) - ch.m_off[sl]))))
    out = {"pairs": int(ch.n), "sum_w": float(w.sum()), "effective_pairs": float(w.sum() ** 2 / (w * w).sum()), "KA1_largest_GeV": ka1}
    hist = {}
    for name, m in (("truth", m_truth), ("bare", m_bare), ("fit", m_fit)):
        hist[name] = np.histogram(m, bins=FINE[res], weights=w)[0]
        out["s68_" + name] = s68(hist[name], FINE[res], cfg["lo"], cfg["hi"])
        out["band_window_" + name] = band_window(m, w, cfg["m0"], cfg["lo"], cfg["hi"])
        out["mean_in_window_" + name] = float((w * m)[(m >= cfg["lo"]) & (m < cfg["hi"])].sum() / out["band_window_" + name][2])
    out["truth_weight_within_3MeV_of_m0"] = float(w[np.abs(m_truth - cfg["m0"]) < 0.003].sum() / w.sum())
    out["truth_weight_inside_the_fine_range"] = float(hist["truth"].sum() / w.sum())
    del ch
    torch.cuda.empty_cache()
    return hist, out


def data_pass(res):
    cfg, rd = DD.RES[res], DD.RES[res]["read"]
    h = {"os": np.zeros(FINE[res].size - 1), "ss": np.zeros(FINE[res].size - 1)}
    n, bw = {"os": 0, "ss": 0}, np.zeros(3)
    for key, name in (("os", "dimuon_pairs_v1"), ("ss", "dimuon_pairs_ss_v1")):
        if key == "ss" and res == "J":
            continue                                            # the J/psi's background is the side-band line, not same-sign pairs
        for v, m, ev in DD.parts(name, rd[0], rd[1], cfg["steps"]):
            h[key] += np.histogram(m, bins=FINE[res])[0]
            n[key] += m.size
            if key == "os":
                bw += np.array(band_window(m, None, cfg["m0"], cfg["lo"], cfg["hi"]))
    return h, {"pairs_read_OS": n["os"], "pairs_read_SS": n["ss"], "band_window_OS": [float(v) for v in bw]}


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    fields = np.load(os.path.join(HERE, "nd_step2_fields.npz"))
    x = torch.as_tensor(fields["n2p0"], dtype=F64, device=DEV)
    ref = json.load(open(os.path.join(HERE, "nd_data.json"), encoding="utf-8"))
    out, save = {"label": "probe, sandbox; data readings are not results", "fields": "nd_step2_fields.npz n2p0 (2 sigma68, directions as stored)"}, {}
    for res in ("J", "Z"):
        cfg = NJ.RES[res]
        hm, om = model_pass(res, x)
        log("%s model: %d pairs, sum w %.0f, effective %.0f ; KA1 %.1e GeV ; sigma68 in the window: truth %.5f, bare %.5f, fit %.5f GeV   (%.0f s)"
            % (res, om["pairs"], om["sum_w"], om["effective_pairs"], om["KA1_largest_GeV"], om["s68_truth"], om["s68_bare"], om["s68_fit"], time.time() - t0))
        hd, od = data_pass(res)
        log("%s data: opposite sign %d, same sign %d ; bands and window %s   (%.0f s)" % (res, od["pairs_read_OS"], od["pairs_read_SS"], od["band_window_OS"], time.time() - t0))
        x1, x2 = cfg["lo"] - cfg["m0"], cfg["hi"] - cfg["m0"]
        cen = 0.5 * (FINE[res][:-1] + FINE[res][1:])
        dm = FINE[res][1] - FINE[res][0]
        inwin = (cen >= cfg["lo"]) & (cen < cfg["hi"])
        if res == "J":
            nl, nh, nw = od["band_window_OS"]
            sig_d = nw - line_integral(nl, nh, x1, x2)
            bkg_d = (0.5 * (nl + nh) / DBAND + (nh - nl) / DBAND / (2.0 * UBAND) * (cen - cfg["m0"])) * dm          # the data's line, per fine bin
            scale, bkg = {}, {}
            for name in ("truth", "bare", "fit"):
                ml, mh, mw = om["band_window_" + name]
                scale[name] = sig_d / (mw - line_integral(ml, mh, x1, x2))
                line_m = (0.5 * (ml + mh) / DBAND + (mh - ml) / DBAND / (2.0 * UBAND) * (cen - cfg["m0"])) * dm
                bkg[name] = bkg_d - scale[name] * line_m
            od.update({"signal_in_window": sig_d, "background_share_in_window": 1.0 - sig_d / nw})
            ka3 = [float(a - b) for a, b in zip(od["band_window_OS"][:2], ref["J"]["band_counts"])]
            od["KA3_band_counts_minus_reference"] = ka3
        else:
            sig_d = float((hd["os"] - KSS_Z * hd["ss"])[inwin].sum())
            scale = {name: sig_d / float(hm[name][inwin].sum()) for name in ("truth", "bare", "fit")}
            scale["truth"] = scale["bare"]                       # the truth is shown with the bare kernel's normalisation: same pairs, same weights
            bkg = {name: KSS_Z * hd["ss"] for name in ("truth", "bare", "fit")}
            od.update({"signal_in_window": sig_d, "background_share_in_window": 1.0 - sig_d / float(hd["os"][inwin].sum())})
        if res == "J":
            scale["truth"] = scale["bare"]
        sub = hd["os"] - bkg["fit"]
        od["s68_data_minus_background"] = s68(np.clip(sub, 0.0, None), FINE[res], cfg["lo"], cfg["hi"])
        od["KA2_pairs_minus_reference"] = [od["pairs_read_OS"] - ref[res]["pairs_read_OS"]] + ([od["pairs_read_SS"] - ref[res]["pairs_read_SS"]] if res == "Z" else [])
        out[res] = {"model": om, "data": od, "scale": scale, "window": [cfg["lo"], cfg["hi"]], "m0": cfg["m0"]}
        for name in ("truth", "bare", "fit"):
            save["%s_model_%s" % (res, name)] = scale[name] * hm[name]
            save["%s_background_%s" % (res, name)] = bkg[name]
        save["%s_data_os" % res], save["%s_data_ss" % res], save["%s_edges" % res] = hd["os"], hd["ss"], FINE[res]
        # ---- ratio in display bins inside the frozen window
        nb = 10 if res == "J" else 50
        reb = lambda a: a.reshape(-1, nb).sum(axis=1)
        cen_c = reb(cen) / nb
        k = (cen_c >= cfg["lo"]) & (cen_c < cfg["hi"])
        for name in ("bare", "fit"):
            pred = reb(scale[name] * hm[name] + bkg[name])
            r = reb(hd["os"])[k] / pred[k]
            out[res]["largest_departure_of_ratio_from_1_" + name] = float(np.max(np.abs(r - 1.0)))
            out[res]["chi2_per_bin_data_errors_only_" + name] = float(np.mean((reb(hd["os"])[k] - pred[k]) ** 2 / np.maximum(reb(hd["os"])[k], 1.0)))
        log("%s: signal in window %.0f, background share %.4f ; sigma68 of data minus background %.5f GeV ; ratio's largest departure from 1: bare %.3f, fit %.3f ; chi2/bin (data errors only): bare %.1f, fit %.1f"
            % (res, sig_d, od["background_share_in_window"], od["s68_data_minus_background"], out[res]["largest_departure_of_ratio_from_1_bare"],
               out[res]["largest_departure_of_ratio_from_1_fit"], out[res]["chi2_per_bin_data_errors_only_bare"], out[res]["chi2_per_bin_data_errors_only_fit"]))
    # ---- known answers and predictions
    J, Z = out["J"], out["Z"]
    out["known_answers"] = {
        "KA1": {"Z_GeV": Z["model"]["KA1_largest_GeV"], "J_GeV": J["model"]["KA1_largest_GeV"], "pass": bool(Z["model"]["KA1_largest_GeV"] < 1e-9 and J["model"]["KA1_largest_GeV"] < 1e-10)},
        "KA2": {"differences": Z["data"]["KA2_pairs_minus_reference"] + J["data"]["KA2_pairs_minus_reference"],
                "pass": bool(all(d == 0 for d in Z["data"]["KA2_pairs_minus_reference"] + J["data"]["KA2_pairs_minus_reference"]))},
        "KA3": {"differences": J["data"]["KA3_band_counts_minus_reference"], "pass": bool(all(abs(d) < 0.5 for d in J["data"]["KA3_band_counts_minus_reference"]))}}
    fj, fz = J["model"]["s68_fit"] / J["model"]["s68_bare"], Z["model"]["s68_fit"] / Z["model"]["s68_bare"]
    out["predictions"] = {
        "PS1": {"truth_weight_within_3MeV": J["model"]["truth_weight_within_3MeV_of_m0"], "hit": bool(J["model"]["truth_weight_within_3MeV_of_m0"] > 0.85)},
        "PS2": {"factor": fj, "hit": bool(1.05 <= fj <= 1.15)},
        "PS3": {"factor": fz, "hit": bool(1.01 <= fz <= 1.06)},
        "PS4": {"Z": Z["largest_departure_of_ratio_from_1_fit"], "J": J["largest_departure_of_ratio_from_1_fit"],
                "hit": bool(Z["largest_departure_of_ratio_from_1_fit"] < 0.05 and J["largest_departure_of_ratio_from_1_fit"] > 0.05)}}
    log("known answers: " + json.dumps(out["known_answers"]))
    log("predictions: " + json.dumps(out["predictions"]))
    out["wall_s"] = time.time() - t0
    np.savez_compressed(os.path.join(HERE, "nd_spectra.npz"), **save)
    json.dump(out, open(os.path.join(HERE, "nd_spectra.json"), "w", encoding="utf-8"), indent=1)
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
