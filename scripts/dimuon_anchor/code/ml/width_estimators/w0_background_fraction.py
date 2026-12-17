"""W0: background fraction under the J/psi peak for estimators A and B.

b = B(M0) / H(peak);  FWHM_raw/FWHM_signal = sqrt(ln(2/(1-b))/ln 2).

estimator B: global 1 MeV +-150 MeV histogram, sideband polynomial |m-M0|>60 MeV.
estimator A: the 12 training cells, Gaussian + quadratic fit (measure_anchor form),
             background and Gaussian peak heights summed over cells.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402


def ratio_from_b(b):
    return float(np.sqrt(np.log(2.0 / (1.0 - b)) / np.log(2.0))) if b < 1 else float("nan")


def main():
    rep = {"m0_GeV": C.M0, "formula": "FWHM_raw/FWHM_signal = sqrt(ln(2/(1-b))/ln 2)",
           "b_definition": "B at m=M0 divided by signal peak height above background"}

    m = C.load_single_shard_window()
    h1, e1, c1 = C.hist1d(m, C.M0 - 0.15, C.M0 + 0.15, 300)
    raw1 = C.fwhm(h1, c1)
    k = int(np.argmax(h1))
    rep["estimator_B"] = {"sample": "first OS shard, +-150 MeV, 1 MeV bins",
                          "n_data": int(m.size), "raw_fwhm_MeV": raw1 * 1000,
                          "peak_bin_GeV": float(c1[k]), "orders": {}}
    for order in (1, 2, 3):
        side = np.abs(c1 - C.M0) > C.SB_START
        coeff = np.polyfit(c1[side], h1[side], order)
        bg = np.polyval(coeff, c1)
        b0 = float(np.polyval(coeff, C.M0))
        H = float(h1[k] - bg[k])
        b = b0 / H
        rep["estimator_B"]["orders"][f"order_{order}"] = {
            "coeff": [float(v) for v in coeff],
            "B_at_M0_per_bin": b0,
            "H_peak_above_bg_per_bin": H,
            "b": b,
            "predicted_ratio": ratio_from_b(b),
            "measured_ratio_vs_order2_fwhm": raw1 / 0.06086709172719695,
        }

    h, edges, c = C.load_anchor()
    rows = []
    Btot = 0.0
    Htot = 0.0
    for ie, ip in C.TRAIN_CELLS:
        hc = C.cell_hist(h, ie, ip)
        fit = C.fit_gauss_poly(hc, c)
        A, mu, sig, bb0, bb1, bb2 = fit["params"]
        B = C.bg_height_at_m0(fit["params"], fit["x0"])
        rows.append({"ie": ie, "ip": ip,
                     "abseta": [float(C.ETA_EDGES[ie]), float(C.ETA_EDGES[ie + 1])],
                     "apt": [float(C.PT_EDGES[ip]), float(C.PT_EDGES[ip + 1])],
                     "n_window": float(hc.sum()),
                     "A": float(A), "sigma_MeV": float(sig * 1000),
                     "mu_GeV": float(mu), "B_at_M0_per_bin": B,
                     "b_cell": float(B / A), "chi2_ndf": fit["chi2_ndf"]})
        Btot += B
        Htot += float(A)
    bA = Btot / Htot
    rep["estimator_A"] = {
        "n_cells": len(rows), "cells": rows,
        "B_total_at_M0_per_bin": Btot, "H_total_per_bin": Htot,
        "b": bA, "predicted_ratio": ratio_from_b(bA),
        "measured_ratio_vs_order2_fwhm": 0.06992 / 0.06086709172719695,
        "note": ("heights are counts per 0.5 MeV bin; summing cells weights by yield. "
                 "H is the fitted Gaussian amplitude A, i.e. the peak height of the "
                 "signal model without background."),
    }
    # Independent arithmetic cross-check from the inclusive anchor fit:
    # b = (B/S) * (sigma sqrt(2 pi) / window), because the signal peak height
    # per bin is yield*binw/(sigma sqrt(2pi)) and the background per bin is
    # B*binw/window.
    anc = json.loads(C.ANCHOR_JSON.read_text(encoding="utf-8"))
    j = anc["regions"]["jpsi"]["inclusive"]
    nwin = float(j["n_window"])
    yld = float(j["fit"]["yield_events"])
    sig_inc = float(j["fit"]["sigma"])
    window = 3.60 - 2.55
    bs = (nwin - yld) / yld
    b_inc = bs * sig_inc * np.sqrt(2.0 * np.pi) / window
    rep["inclusive_crosscheck"] = {
        "n_window": nwin, "yield_events": yld, "B_over_S": bs,
        "sigma_MeV": sig_inc * 1000, "mass_window_GeV": window,
        "b_predicted": b_inc,
        "formula": "b = (B/S) * sigma*sqrt(2*pi)/window",
        "note": ("independent of any sideband polynomial; uses the inclusive "
                 "Gaussian fit yield and the 1.05 GeV window. It agrees with "
                 "the per-cell estimator-A b, not with the order-2/3 sideband b."),
    }
    rep["comparison"] = {
        "raw_global_MeV": raw1 * 1000,
        "bgsub_order1_MeV": 64.24985065096101,
        "bgsub_order2_MeV": 60.86709172719695,
        "bgsub_order3_MeV": 60.797634910978445,
        "measured_ratio_order1": raw1 / 0.06424985065096101,
        "measured_ratio_order2": raw1 / 0.06086709172719695,
        "measured_ratio_order3": raw1 / 0.060797634910978445,
        "needed_b_for_13pct": float(1.0 - 2.0 / np.exp((1.13 ** 2) * np.log(2.0))),
        "needed_b_for_15pct": float(1.0 - 2.0 / np.exp((1.15 ** 2) * np.log(2.0))),
    }
    C.write_json("w0_background_fraction.json", rep)
    print("B raw FWHM", raw1 * 1000)
    for o, v in rep["estimator_B"]["orders"].items():
        print(o, "b", v["b"], "pred", v["predicted_ratio"], "meas", v["measured_ratio_vs_order2_fwhm"])
    print("A b", bA, "pred", ratio_from_b(bA))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
