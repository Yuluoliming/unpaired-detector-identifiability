"""W5: known-answer injection test for the two width estimators.

Truth
-----
signal : the 12 training-cell Gaussian mixture from the estimator-A fits
         (W3 JSON), i.e. exactly the shape estimator A assumes.  Its FWHM is
         computed on a 0.1 MeV grid.
background : same-sign template from W4, per training cell, 0.5 MeV bins.
level : b = B_peak / H_signal from W0's estimator-A value (0.0843), which is
        independently reproduced by the inclusive anchor fit (0.0811).
events : the full opposite-sign +-150 MeV count.

For each of N toys the per-cell signal and background templates are added and
Poisson-fluctuated.  Estimator A fits each cell (Gaussian + quadratic) and
mixes the fitted Gaussians; estimator B sums the cells and subtracts a
sideband polynomial (orders 1,2,3).  Bias = measured - truth.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

NTOY = int(sys.argv[1]) if len(sys.argv) > 1 else 50
B_INPUT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.08425583101151028
SHAPE = sys.argv[3] if len(sys.argv) > 3 else "gauss"
SEED = 20261104


def load_cells():
    rep = json.loads((C.OUT / "w3_cellwise_estimatorA.json").read_text(encoding="utf-8"))
    cells = {(c["ie"], c["ip"]): c for c in rep["cells"]}
    return [cells[k] for k in C.TRAIN_CELLS]


def signal_mix(cells, grid):
    y = np.zeros_like(grid, dtype=float)
    for c in cells:
        y += c["A"] * np.exp(-0.5 * ((grid - c["mu_GeV"]) / (c["sigma_MeV"] / 1000.0)) ** 2)
    return y


def main():
    w4 = np.load(C.OUT / "w4_samesign_template.npz")
    centers = w4["centers"]
    ss_cells = np.clip(w4["ss_cells"], 0, None).astype(float)
    os_total = w4["os_total"].astype(float)
    inwin = np.abs(centers - C.M0) <= 0.15
    cells = load_cells()

    sig_cells = np.zeros((len(centers), len(cells)), dtype=float)
    if SHAPE == "w3":
        w3 = np.load(C.OUT / "w3_cellwise_estimatorA.npz")
        for j in range(len(cells)):
            sig_cells[:, j] = np.interp(centers, w3["centers"], w3["resid_cells"][:, j])
        sig_cells = np.clip(sig_cells, 0.0, None)
    else:
        for j, c in enumerate(cells):
            sig_cells[:, j] = c["A"] * np.exp(-0.5 * ((centers - c["mu_GeV"]) / (c["sigma_MeV"] / 1000.0)) ** 2)
    sig_shape = sig_cells.sum(axis=1)
    bkg_shape = ss_cells.sum(axis=1)
    N = float(os_total[inwin].sum())
    b = B_INPUT
    fS = float(sig_shape[inwin].max() / sig_shape[inwin].sum())
    fB = float(bkg_shape[inwin].max() / bkg_shape[inwin].sum())
    r = b * fS / fB
    S = N / (1.0 + r)
    B = N - S
    sig_cells *= S / sig_cells.sum()
    bkg_cells = ss_cells * (B / ss_cells.sum())
    sig_global = sig_cells.sum(axis=1)
    bkg_global = bkg_cells.sum(axis=1)

    fine = np.linspace(C.M0 - 0.15, C.M0 + 0.15, 6001)
    truth_fine = C.fwhm(signal_mix(cells, fine), fine) * 1000
    truth_hist = C.fwhm(sig_global[inwin], centers[inwin]) * 1000
    truth_ref = truth_hist if SHAPE == "w3" else truth_fine
    rep = {"m0_GeV": C.M0, "n_toys": NTOY, "seed": SEED,
           "b_input": b, "b_from_inclusive": 0.08106506744763665,
           "N_events": N, "S_total": S, "B_total": B,
           "fS_peak": fS, "fB_peak": fB, "B_over_S": r,
           "shape": SHAPE,
           "truth_fwhm_fine_MeV": truth_fine,
           "truth_fwhm_hist_MeV": truth_hist,
           "truth_fwhm_ref_MeV": truth_ref,
           "bias": {}}
    print("N", N, "S", S, "B", B, "b", b, "truth", truth_fine, truth_hist)
    rng = np.random.default_rng(SEED)
    res = {"A": [], "B1": [], "B2": [], "B3": []}
    for it in range(NTOY):
        toy = rng.poisson(sig_cells + bkg_cells)
        # estimator A
        mix = np.zeros_like(fine)
        ok = True
        for j, c in enumerate(cells):
            try:
                fit = C.fit_gauss_poly(toy[:, j].astype(float), centers)
                A, mu, sig, b0, b1, b2 = fit["params"]
                mix += A * np.exp(-0.5 * ((fine - mu) / sig) ** 2)
            except Exception:
                ok = False
                break
        if ok:
            res["A"].append(C.fwhm(mix, fine) * 1000)
        # estimator B
        glob = toy.sum(axis=1)
        for order, key in ((1, "B1"), (2, "B2"), (3, "B3")):
            side = np.abs(centers - C.M0) > C.SB_START
            coeff = np.polyfit(centers[side], glob[side], order)
            sub = glob - np.polyval(coeff, centers)
            res[key].append(C.fwhm(sub[inwin], centers[inwin]) * 1000)
        if (it + 1) % 10 == 0:
            print("toy", it + 1)
    for key, vals in res.items():
        a = np.asarray(vals)
        rep["bias"][key] = {
            "n": int(a.size), "mean_MeV": float(a.mean()),
            "std_MeV": float(a.std(ddof=1)) if a.size > 1 else None,
            "bias_MeV": float(a.mean() - truth_ref),
            "bias_pct": float((a.mean() / truth_ref - 1.0) * 100),
            "min_MeV": float(a.min()), "max_MeV": float(a.max()),
        }
        print(key, rep["bias"][key])
    suffix = "" if abs(b - 0.08425583101151028) < 1e-12 else f"_b{str(b).replace('.','p')}"
    if SHAPE != "gauss":
        suffix += f"_{SHAPE}"
    C.write_json(f"w5_injection{suffix}.json", rep)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
