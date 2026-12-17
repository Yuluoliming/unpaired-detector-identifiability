"""Where does the +13.9% FWHM residual come from: background order or core shape?

The delivered model's global J/psi FWHM is 82 MeV against 72 MeV in the data.
This script separates two explanations that are usually conflated:

  * the background polynomial used to subtract the data (linear/quadratic/cubic);
  * a non-Gaussian signal core (histogram FWHM versus a Gaussian fit).

The simulator is signal-only, so its FWHM is computed raw. The data are
background-subtracted with each polynomial on the sidebands outside +-60 MeV.
A Gaussian-plus-polynomial fit gives the core-only FWHM for both.

Run: python code/ml/fwhm_systematics.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.fastsim import DELIVERED  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
CAP = 200_000
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fwhm_systematics.json"


def kin(mu):
    px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def mass(a, b):
    e = (np.sqrt(a["px"] ** 2 + a["py"] ** 2 + a["pz"] ** 2 + MU ** 2)
         + np.sqrt(b["px"] ** 2 + b["py"] ** 2 + b["pz"] ** 2 + MU ** 2))
    return np.sqrt(np.clip(e ** 2 - (a["px"] + b["px"]) ** 2
                           - (a["py"] + b["py"]) ** 2
                           - (a["pz"] + b["pz"]) ** 2, 1e-9, None))


def fwhm(h, centers):
    h = np.clip(np.asarray(h, float), 0.0, None)
    if h.max() <= 0:
        return float("nan")
    k = int(np.argmax(h))
    half = 0.5 * h[k]
    left = np.where(h[:k + 1] < half)[0]
    right = np.where(h[k:] < half)[0]
    if left.size == 0 or right.size == 0:
        return float("nan")
    i = left[-1]
    j = k + right[0]
    # linear interpolation between the two bins that straddle half maximum
    def cross(i0, i1):
        y0, y1 = h[i0] - half, h[i1] - half
        if y1 == y0:
            return centers[i0]
        return centers[i0] + (centers[i1] - centers[i0]) * (-y0) / (y1 - y0)
    return float(abs(cross(i, i + 1) - cross(j - 1, j))) if j > i else float("nan")


def moments(h, c, mask):
    y = np.clip(np.asarray(h, float)[mask], 0.0, None)
    x = np.asarray(c, float)[mask]
    w = y.sum()
    if w <= 0:
        return {"mean": float("nan"), "sigma": float("nan"),
                "skew": float("nan"), "excess_kurtosis": float("nan")}
    mean = float((x * y).sum() / w)
    m2 = float((y * (x - mean) ** 2).sum() / w)
    m3 = float((y * (x - mean) ** 3).sum() / w)
    m4 = float((y * (x - mean) ** 4).sum() / w)
    return {"mean": mean, "sigma": float(np.sqrt(m2)),
            "skew": m3 / m2 ** 1.5 if m2 > 0 else float("nan"),
            "excess_kurtosis": m4 / m2 ** 2 - 3.0 if m2 > 0 else float("nan")}


def dgauss_data(x, A1, mu, s1, A2, s2, b0, b1):
    return (A1 * np.exp(-0.5 * ((x - mu) / s1) ** 2)
            + A2 * np.exp(-0.5 * ((x - mu) / s2) ** 2)
            + b0 + b1 * (x - M0))


def dgauss_sim(x, A1, mu, s1, A2, s2, b0):
    return (A1 * np.exp(-0.5 * ((x - mu) / s1) ** 2)
            + A2 * np.exp(-0.5 * ((x - mu) / s2) ** 2) + b0)


def fit_double(h, c, kind):
    """Two-Gaussian core, with or without a linear background.

    The two widths are fitted separately and then sorted, so the reported
    narrow/wide pair does not depend on the starting order.  The total FWHM is
    evaluated from the fitted signal shape, not from the histogram.
    """
    side = np.abs(c - M0) > 0.06
    peak = float(np.max(h))
    base = float(np.median(h[side]))
    if kind == "data":
        p0 = [0.75 * peak, M0, 0.025, 0.25 * peak, 0.07, base, 0.0]
        bounds = ([0, M0 - 0.04, 0.003, 0, 0.02, 0.0, -np.inf],
                  [np.inf, M0 + 0.04, 0.06, np.inf, 0.16, np.inf, np.inf])
        model = dgauss_data
    else:
        p0 = [0.75 * peak, M0, 0.025, 0.25 * peak, 0.07, 0.0]
        bounds = ([0, M0 - 0.04, 0.003, 0, 0.02, 0.0],
                  [np.inf, M0 + 0.04, 0.06, np.inf, 0.16, np.inf])
        model = dgauss_sim
    try:
        popt, _ = optimize.curve_fit(model, c, h, p0=p0, bounds=bounds,
                                     maxfev=200000)
    except Exception as exc:
        print(f"double-gauss fit failed ({kind}): {exc}")
        return None
    if kind == "data":
        A1, mu, s1, A2, s2, b0, b1 = popt
    else:
        A1, mu, s1, A2, s2, b0 = popt
        b1 = 0.0
    if s1 > s2:
        A1, A2, s1, s2 = A2, A1, s2, s1
    norm1, norm2 = A1 * s1, A2 * s2
    frac_wide = float(norm2 / (norm1 + norm2)) if norm1 + norm2 > 0 else float("nan")
    xx = np.linspace(M0 - 0.15, M0 + 0.15, 3001)
    sig = (A1 * np.exp(-0.5 * ((xx - mu) / s1) ** 2)
           + A2 * np.exp(-0.5 * ((xx - mu) / s2) ** 2))
    fw = fwhm(sig, xx)
    return {"sigma_narrow_MeV": float(s1 * 1000),
            "sigma_wide_MeV": float(s2 * 1000),
            "wide_fraction": frac_wide,
            "model_fwhm_MeV": float(fw * 1000),
            "mu_MeV": float((mu - M0) * 1000)}


def gauss_poly(x, A, mu, sig, b0, b1, b2, b3):
    return A * np.exp(-0.5 * ((x - mu) / sig) ** 2) + b0 + b1 * (x - M0) + b2 * (x - M0) ** 2 + b3 * (x - M0) ** 3


def fit_gauss(h, c, order):
    side = np.abs(c - M0) > 0.06
    p0 = [h.max(), M0, 0.03] + [np.median(h[side])] + [0.0] * 3
    bounds = ([0, M0 - 0.05, 0.005] + [-np.inf] * 4,
              [np.inf, M0 + 0.05, 0.10] + [np.inf] * 4)
    try:
        popt, _ = optimize.curve_fit(gauss_poly, c, h, p0=p0, bounds=bounds, maxfev=20000)
        return float(popt[2]), float(2.354820045 * popt[2])
    except Exception:
        return float("nan"), float("nan")


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    data = mass(build(d["pt1"], d["eta1"], d["phi1"]),
                build(d["pt2"], d["eta2"], d["phi2"]))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    k1, k2 = kin(t1), kin(t2)
    ck = torch.load(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / DELIVERED, map_location="cpu")
    state = ck["state_dict"] if "state_dict" in ck else ck
    net = NeuralResponse(n_components=int(state["head_w.weight"].shape[0]),
                         hidden=int(state["trunk.0.weight"].shape[0]),
                         n_layers=sum(1 for key in state if key.startswith("trunk.")
                                      and key.endswith(".weight")),
                         sig_hi=tuple(float(x) for x in state["sig_hi"].tolist()))
    net.load_state_dict(state); net.eval()
    sims = []
    for mu, seed, q in ((t1, 11, d["q1"]), (t2, 12, d["q2"])):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.as_tensor(q, dtype=torch.float32), generator=g)
        sims.append(build(np.asarray(pt) * (1 + abc[:, 0].numpy()),
                          eta + abc[:, 1].numpy(), phi + abc[:, 2].numpy()))
    sim = mass(*sims)

    lo, hi, nb = M0 - 0.15, M0 + 0.15, 300
    edges = np.linspace(lo, hi, nb + 1)
    c = 0.5 * (edges[:-1] + edges[1:])
    hd, _ = np.histogram(data, bins=edges)
    hs, _ = np.histogram(sim, bins=edges)
    side = np.abs(c - M0) > 0.06
    rows = {}
    for order in (1, 2, 3):
        # background polynomial on the data sidebands only
        bg = np.polyval(np.polyfit(c[side], hd[side], order), c)
        hd_sig = np.clip(hd - bg, 0.0, None)
        f_data = fwhm(hd_sig, c)
        f_sim = fwhm(hs, c)
        s_data, g_data = fit_gauss(hd, c, order)
        s_sim, g_sim = fit_gauss(hs, c, order)
        rows[f"order_{order}"] = {
            "fwhm_data_MeV": f_data * 1000,
            "fwhm_sim_MeV": f_sim * 1000,
            "fwhm_ratio": f_sim / f_data,
            "gauss_fwhm_data_MeV": g_data * 1000,
            "gauss_fwhm_sim_MeV": g_sim * 1000,
            "gauss_fwhm_ratio": g_sim / g_data,
            "data_hist_over_gauss": f_data / g_data,
            "sim_hist_over_gauss": f_sim / g_sim,
        }
        print(f"order {order}: hist FWHM data {f_data*1000:.1f} sim {f_sim*1000:.1f} "
              f"ratio {f_sim/f_data:.3f}; gauss ratio {g_sim/g_data:.3f}")

    # core-shape metrics at the middle background order (order 2)
    bg2 = np.polyval(np.polyfit(c[side], hd[side], 2), c)
    hd2 = np.clip(hd - bg2, 0.0, None)
    m60 = np.abs(c - M0) <= 0.06
    m150 = np.abs(c - M0) <= 0.15
    core = {
        "data_core": moments(hd2, c, m60),
        "sim_core": moments(hs, c, m60),
        "data_full": moments(hd2, c, m150),
        "sim_full": moments(hs, c, m150),
        "double_gauss_data": fit_double(hd, c, "data"),
        "double_gauss_sim": fit_double(hs, c, "sim"),
    }
    dg_d, dg_s = core["double_gauss_data"], core["double_gauss_sim"]
    if dg_d and dg_s:
        core["double_gauss_fwhm_ratio"] = dg_s["model_fwhm_MeV"] / dg_d["model_fwhm_MeV"]
        core["double_gauss_wide_fraction_delta"] = (dg_s["wide_fraction"]
                                                    - dg_d["wide_fraction"])
    rep = {
        "window_MeV": [lo * 1000, hi * 1000],
        "n_data": int(data.size), "n_sim": int(sim.size),
        "models": rows,
        "core_shape": core,
        "reading": ("if the histogram ratio is stable across background orders, "
                    "the residual is not the background subtraction; if the "
                    "histogram ratio exceeds the Gaussian-fit ratio in both data "
                    "and simulation, the excess is in the non-Gaussian tails"),
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())