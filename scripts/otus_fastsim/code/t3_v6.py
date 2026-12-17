# -*- coding: utf-8 -*-
"""T3 V6: Z peak, data vs MC (description only; no correction).

Task book V6 (docs/OTUS_FASTSIM_T3_DATA_VERIFICATION_FOR_DEEPSEEK_2026-11-05.md,
lines 150-160).

Selection (V6.1) -- identical on both sides:
  * take the two highest-pT reco muons of the event;
  * both pT > 20 GeV, both |eta| < 2.4, opposite charge;
  * no ID or isolation requirement (the data file has no such branches);
  * m_mumu from the two muons' (pT, eta, phi, mass).

Classification (V6.2): the |eta| bins of the D4 grid (edges 0, 0.6, 1.2, 1.8, 2.4).
A pair belongs to class "eta_a_b" only when *both* muons are in that bin.
Class "all" keeps every selected pair, including pairs whose two muons fall in
different eta bins (so the four eta classes do not sum to "all").

Statistics (V6.3): median and sigma68 = (q84 - q16)/2 of m_mumu for
81 <= m < 101 GeV; bootstrap over events, 100 resamples, seed 20261105.
There is one selected pair per event, so resampling pairs == resampling events.

Fit (V6.4): ( Breit-Wigner(M_Z, Gamma_Z) (x) Gauss(dm, sigma) ) + a + b*(m - M_Z),
binned chi2 with Poisson errors, fit range 76-106 GeV, bin width 0.5 GeV.
M_Z = 91.1876 GeV and Gamma_Z = 2.4952 GeV are fixed to the PDG 2024 values and
are *not* fitted. The BW is the non-relativistic Lorentzian with HWHM = Gamma_Z/2
(this modelling choice is recorded in the output JSON). sigma and dm are free.

Data file: the whole file is read by default (the task book allows the first 2e7
events, reading everything is cheaper to justify than a prefix). The number of
events actually read is recorded in the JSON as data_events_read. An optional
--data-limit / --mc-limit still works for quick tests (implemented through
TTree.iterate, because uproot.iterate silently ignores entry_stop).

Output: verify/V6_zpeak_data_vs_mc.json, verify/V6_zpeak_<class>.png.
"""
import argparse
import json
import os
import sys
import time

import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import uproot  # noqa: E402
from scipy.optimize import curve_fit  # noqa: E402
from scipy.signal import fftconvolve  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from t3_common import MC, DATA_DIMUON, VERIFY, ETA_EDGES, SEED, stats, dump  # noqa: E402

# --------------------------------------------------------------------------
# fixed constants
# --------------------------------------------------------------------------
MZ = 91.1876          # PDG 2024: M_Z = 91.1876 +- 0.0021 GeV
GZ = 2.4952           # PDG 2024: Gamma_Z = 2.4952 +- 0.0023 GeV
PT_MIN = 20.0
ETA_MAX = 2.4
WIN_LO, WIN_HI = 81.0, 101.0
FIT_LO, FIT_HI = 76.0, 106.0
BIN_W = 0.5
NBOOT = 100
BRANCHES = ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"]

CLASSES = ["all", "eta_0p0_0p6", "eta_0p6_1p2", "eta_1p2_1p8", "eta_1p8_2p4"]
BIN_OF_CLASS = {"eta_0p0_0p6": 0, "eta_0p6_1p2": 1, "eta_1p2_1p8": 2, "eta_1p8_2p4": 3}

# convolution grid (dx = 0.05 GeV, +-60 GeV around M_Z; tails beyond are negligible)
DX = 0.05
XK = np.arange(-60.0, 60.0 + 0.5 * DX, DX)
_BW_HWHM = 0.5 * GZ
BWW = (_BW_HWHM / np.pi) / (XK * XK + _BW_HWHM * _BW_HWHM)
BWW = BWW / (BWW.sum() * DX)


# --------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------
def select_pairs(ch):
    """Two leading-pT reco muons per event, opposite charge, pT>20, |eta|<2.4.

    Returns dict with m (GeV), bin (0..3 = |eta| bin of both muons, -1 if the two
    muons are in different bins), n_ge2 (events with >=2 reco muons).
    """
    cnt = np.asarray(ak.to_numpy(ch["nMuon"]), dtype=np.int64)
    nev = cnt.size

    def flat(name):
        return np.asarray(ak.to_numpy(ak.flatten(ch[name], axis=1)), dtype=np.float64)

    pt = flat("Muon_pt")
    eta = flat("Muon_eta")
    phi = flat("Muon_phi")
    mass = flat("Muon_mass")
    charge = flat("Muon_charge")
    if pt.size != int(cnt.sum()):
        raise RuntimeError("jagged size mismatch: %d vs %d" % (pt.size, cnt.sum()))

    # sort each event's muons by decreasing pT: primary key event index,
    # secondary key -pT (np.lexsort: last key is primary)
    ev_of_mu = np.repeat(np.arange(nev, dtype=np.int64), cnt)
    order = np.lexsort((-pt, ev_of_mu))
    pt = pt[order]
    eta = eta[order]
    phi = phi[order]
    mass = mass[order]
    charge = charge[order]

    off = np.concatenate(([0], np.cumsum(cnt)))
    n2 = np.flatnonzero(cnt >= 2)          # events with at least two muons
    i0 = off[n2]
    i1 = i0 + 1

    p0, p1 = pt[i0], pt[i1]
    e0, e1 = eta[i0], eta[i1]
    f0, f1 = phi[i0], phi[i1]
    m0, m1 = mass[i0], mass[i1]
    q0, q1 = charge[i0], charge[i1]

    sel = (
        (q0 * q1 < 0.0)
        & (p0 > PT_MIN) & (p1 > PT_MIN)
        & (np.abs(e0) < ETA_MAX) & (np.abs(e1) < ETA_MAX)
    )

    # invariant mass of the pair: m^2 = m0^2 + m1^2 + 2(E0 E1 - p0.p1)
    E0 = np.sqrt(p0 * p0 * np.cosh(e0) ** 2 + m0 * m0)
    E1 = np.sqrt(p1 * p1 * np.cosh(e1) ** 2 + m1 * m1)
    pz0 = p0 * np.sinh(e0)
    pz1 = p1 * np.sinh(e1)
    m2 = m0 * m0 + m1 * m1 + 2.0 * (E0 * E1 - p0 * p1 * np.cos(f0 - f1) - pz0 * pz1)
    m = np.sqrt(np.maximum(m2, 0.0))

    # D4 |eta| bin; both muons must be inside |eta| < 2.4 (upper edge excluded)
    ib0 = np.searchsorted(ETA_EDGES, np.abs(e0), side="right") - 1
    ib1 = np.searchsorted(ETA_EDGES, np.abs(e1), side="right") - 1
    same = ib0 == ib1
    ib = np.where(same, ib0, -1)

    return {"m": m[sel], "bin": ib[sel], "n_ge2": int(n2.size)}


def iter_chunks(path, step, n_max):
    # NOTE: the top-level uproot.iterate() in uproot 5.7.6 has no
    # entry_start/entry_stop arguments and silently ignores them when passed in
    # **options; the TTree.iterate() method does support them, so open the tree
    # explicitly here.
    with uproot.open(path) as fh:
        tree = fh["Events"]
        kw = dict(expressions=list(BRANCHES), step_size=step, library="ak")
        if n_max is not None:
            kw["entry_stop"] = int(n_max)
        for ch in tree.iterate(**kw):
            yield ch


def accumulate(path, n_max, step, tag):
    """Read one sample and collect m_mumu per class in the fit range."""
    t0 = time.time()
    vals = {c: [] for c in CLASSES}
    n_events = 0
    n_ge2 = 0
    n_pairs = 0
    for ch in iter_chunks(path, step, n_max):
        nev = int(len(ch["nMuon"]))
        n_events += nev
        d = select_pairs(ch)
        n_ge2 += d["n_ge2"]
        n_pairs += d["m"].size
        m = d["m"]
        ib = d["bin"]
        keep = (m >= FIT_LO) & (m < FIT_HI)
        vals["all"].append(m[keep])
        for cname, ibin in BIN_OF_CLASS.items():
            vals[cname].append(m[keep & (ib == ibin)])
        print("  [%s] %d events, %d pairs passed, %.1fs"
              % (tag, n_events, n_pairs, time.time() - t0), flush=True)
    out = {c: (np.concatenate(v) if v else np.zeros(0)) for c, v in vals.items()}
    meta = {"events_read": int(n_events), "events_with_2mu": int(n_ge2),
            "pairs_passed": int(n_pairs), "elapsed_seconds": round(time.time() - t0, 1)}
    return out, meta


# --------------------------------------------------------------------------
# statistics and bootstrap over events
# --------------------------------------------------------------------------
def _wq_cw(vs, cw, q):
    """Weighted quantile from ascending values vs and their cumulative weights."""
    tot = cw[-1]
    if tot <= 0:
        return float("nan")
    k = int(np.searchsorted(cw, q * tot))
    return float(vs[min(k, vs.size - 1)])


def joint_boot(vd, vm, nboot=NBOOT, seed=SEED):
    """Bootstrap over pairs (= events) of data and MC in the same iteration, so
    that the difference and ratio distributions are correlated draws."""
    vd = np.sort(np.asarray(vd, dtype=np.float64))
    vm = np.sort(np.asarray(vm, dtype=np.float64))
    nd, nm = vd.size, vm.size
    out = {"nboot": int(nboot), "seed": int(seed),
           "note": "one selected pair per event, so resampling pairs == resampling events"}
    if nd < 10 or nm < 10:
        out["std"] = {}
        return out
    acc = {k: [] for k in ("median_data", "median_mc", "sigma68_data", "sigma68_mc",
                           "diff_med", "ratio_med", "diff_s68", "ratio_s68")}
    rng = np.random.default_rng(seed)
    for _ in range(nboot):
        wd = np.bincount(rng.integers(0, nd, nd), minlength=nd).astype(np.float64)
        wm = np.bincount(rng.integers(0, nm, nm), minlength=nm).astype(np.float64)
        cwd = np.cumsum(wd)
        cwm = np.cumsum(wm)
        qd = [_wq_cw(vd, cwd, q) for q in (0.16, 0.50, 0.84)]
        qm = [_wq_cw(vm, cwm, q) for q in (0.16, 0.50, 0.84)]
        med_d, s68_d = qd[1], 0.5 * (qd[2] - qd[0])
        med_m, s68_m = qm[1], 0.5 * (qm[2] - qm[0])
        acc["median_data"].append(med_d)
        acc["median_mc"].append(med_m)
        acc["sigma68_data"].append(s68_d)
        acc["sigma68_mc"].append(s68_m)
        acc["diff_med"].append(med_d - med_m)
        acc["ratio_med"].append(med_d / med_m if med_m != 0 else np.nan)
        acc["diff_s68"].append(s68_d - s68_m)
        acc["ratio_s68"].append(s68_d / s68_m if s68_m != 0 else np.nan)
    out["std"] = {k: float(np.nanstd(v, ddof=1)) if len(v) > 1 else None
                  for k, v in acc.items()}
    return out


def class_stats(md, mm):
    """Median / sigma68 in the 81-101 GeV window, with bootstrap errors."""
    wd = md[(md >= WIN_LO) & (md < WIN_HI)]
    wm = mm[(mm >= WIN_LO) & (mm < WIN_HI)]
    sd, sm = stats(wd), stats(wm)
    bt = joint_boot(wd, wm)
    e = bt["std"]
    res = {
        "N_data": int(wd.size), "N_mc": int(wm.size),
        "median_data": sd["med"], "median_mc": sm["med"],
        "sigma68_data": sd["sigma68"], "sigma68_mc": sm["sigma68"],
        "median_data_err": e.get("median_data"), "median_mc_err": e.get("median_mc"),
        "sigma68_data_err": e.get("sigma68_data"), "sigma68_mc_err": e.get("sigma68_mc"),
        "diff": (sd["med"] - sm["med"]) if (sd["med"] is not None and sm["med"] is not None) else None,
        "diff_err": e.get("diff_med"),
        "ratio": (sd["med"] / sm["med"]) if (sd["med"] and sm["med"]) else None,
        "ratio_err": e.get("ratio_med"),
        "sigma68_diff": (sd["sigma68"] - sm["sigma68"]) if (sd["sigma68"] is not None and sm["sigma68"] is not None) else None,
        "sigma68_diff_err": e.get("diff_s68"),
        "sigma68_ratio": (sd["sigma68"] / sm["sigma68"]) if (sd["sigma68"] and sm["sigma68"]) else None,
        "sigma68_ratio_err": e.get("ratio_s68"),
        "window_GeV": [WIN_LO, WIN_HI],
        "sigma68_definition": "(q84 - q16) / 2",
        "bootstrap": bt,
    }
    return res, wd, wm


# --------------------------------------------------------------------------
# fit: Breit-Wigner (x) Gauss + linear background
# --------------------------------------------------------------------------
def shape_bw_gauss(x, dm, sig):
    """Normalised density (per GeV) of BW(x) (x) Gauss(dm, sig), evaluated at x."""
    x = np.asarray(x, dtype=np.float64)
    g = np.exp(-0.5 * ((XK - dm) / sig) ** 2)
    g /= g.sum() * DX
    conv = fftconvolve(BWW, g, mode="same") * DX
    return np.interp(x - MZ, XK, conv)


def model(x, amp, dm, sig, a, b):
    # amp = signal yield; a = background level per bin at m = M_Z;
    # b = background slope per bin per GeV
    return BIN_W * amp * shape_bw_gauss(x, dm, sig) + a + b * (x - MZ)


def fit_mass(mvals):
    """Binned chi2 fit on the 76-106 GeV histogram (0.5 GeV bins)."""
    m = np.asarray(mvals, dtype=np.float64)
    m = m[(m >= FIT_LO) & (m < FIT_HI)]
    edges = np.arange(FIT_LO, FIT_HI + 0.5 * BIN_W, BIN_W)
    y, _ = np.histogram(m, bins=edges)
    x = 0.5 * (edges[1:] + edges[:-1])
    yerr = np.sqrt(y + 1.0)
    n_win = int(np.sum((m >= WIN_LO) & (m < WIN_HI)))

    in_sb = (x < 80.0) | (x > 102.0)
    a0 = float(np.median(y[in_sb])) if np.any(in_sb) else 1.0
    a0 = max(a0, 1.0)
    bm = max(5.0 * a0, 50.0)
    p0 = [max(float(n_win), 10.0), 0.0, 2.0, a0, 0.0]
    lo = [0.0, -6.0, 0.3, 0.0, -bm]
    hi = [10.0 * max(float(n_win), 1e3), 6.0, 20.0, 10.0 * a0, bm]

    out = {
        "fit_model": ("BW(M_Z=91.1876, Gamma_Z=2.4952) (x) Gauss(dm, sigma) "
                      "+ a + b*(m - M_Z); binned chi2; fit range 76-106 GeV; "
                      "bin width 0.5 GeV"),
        "bw_form": ("non-relativistic Breit-Wigner, density (1/pi)*(G/2)/((m-M)^2+(G/2)^2) "
                    "with M = 91.1876, G = 2.4952 (PDG 2024); HWHM = 1.2476 GeV"),
        "pdg_values": {"M_Z_GeV": MZ, "Gamma_Z_GeV": GZ,
                       "source": "PDG 2024 review (M_Z = 91.1876 +- 0.0021, Gamma_Z = 2.4952 +- 0.0023)"},
        "fit_range_GeV": [FIT_LO, FIT_HI],
        "bin_width_GeV": BIN_W,
        "n_bins": int(x.size),
        "n_pairs_fit_range": int(m.size),
        "errors": "Poisson, sigma_i = sqrt(N_i + 1), absolute sigma",
    }
    try:
        popt, pcov, infodict, mesg, ier = curve_fit(
            model, x, y, p0=p0, sigma=yerr, absolute_sigma=True,
            bounds=(lo, hi), maxfev=40000, full_output=True)
    except Exception as exc:                     # noqa: BLE001 - reported, not raised
        out.update({"converged": False, "status_ier": None,
                    "message": "%s: %s" % (type(exc).__name__, exc),
                    "params": None, "param_errors": None,
                    "chi2": None, "ndf": None, "chi2_ndf": None})
        return out, (x, y, yerr), None

    diag = np.diag(pcov) if pcov is not None else np.array([np.nan])
    good = (ier in (1, 2, 3, 4)) and np.all(np.isfinite(popt)) and np.all(diag >= 0) \
        and np.all(np.isfinite(diag))
    chi2 = float(np.sum(((y - model(x, *popt)) / yerr) ** 2))
    ndf = int(x.size - 5)

    names = ["signal_yield", "gauss_shift_GeV", "gauss_width_GeV",
             "bkg_const_per_bin", "bkg_slope_per_bin_per_GeV"]
    errs = np.sqrt(np.maximum(diag, 0.0))
    out.update({
        "converged": bool(good),
        "status_ier": int(ier),
        "message": str(mesg),
        "n_function_evals": int(infodict.get("nfev", -1)) if infodict else None,
        "chi2": chi2, "ndf": ndf, "chi2_ndf": chi2 / ndf if ndf > 0 else None,
        "params": {k: float(v) for k, v in zip(names, popt)},
        "param_errors": {k: float(v) for k, v in zip(names, errs)},
        "gauss_shift_GeV": float(popt[1]), "gauss_shift_err_GeV": float(errs[1]),
        "gauss_width_GeV": float(popt[2]), "gauss_width_err_GeV": float(errs[2]),
        "note": ("gauss_shift_GeV is the fitted centre of the Gaussian minus M_Z; "
                 "gauss_width_GeV is its sigma. Both are reco-level quantities "
                 "and are not corrected for resolution or scale biases."),
    })
    return out, (x, y, yerr), popt


# --------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------
def make_plot(cname, m_data, m_mc, fit_d, fit_m, popt_d, popt_m, n_data_read, out_png):
    edges = np.arange(FIT_LO, FIT_HI + 0.5 * BIN_W, BIN_W)
    x = 0.5 * (edges[1:] + edges[:-1])
    yd, _ = np.histogram(m_data, bins=edges)
    ym, _ = np.histogram(m_mc, bins=edges)
    scale = float(yd.sum()) / float(ym.sum()) if ym.sum() > 0 else 1.0
    yms = scale * ym

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(7.2, 6.2), sharex=True,
        gridspec_kw={"height_ratios": [3.4, 1.0], "hspace": 0.06})
    ax.errorbar(x, yd, yerr=np.sqrt(yd), fmt="o", ms=3.0, color="black",
                elinewidth=0.8, capsize=0, label="Data 2012 (DoubleMu, %s events)" % f"{n_data_read:,}")
    ax.stairs(yms, edges, color="tab:blue", lw=1.2,
              label="MC 12353 DYJetsToLL (x %.4g)" % scale)
    if popt_d is not None:
        xf = np.linspace(FIT_LO, FIT_HI, 601)
        ax.plot(xf, model(xf, *popt_d), color="tab:red", lw=1.4,
                label="fit: BW(x)Gauss + lin. bkg, data")
    if popt_m is not None:
        xf = np.linspace(FIT_LO, FIT_HI, 601)
        ax.plot(xf, scale * model(xf, *popt_m), color="tab:orange", ls="--", lw=1.3,
                label="fit: BW(x)Gauss + lin. bkg, MC (scaled)")

    title = {"all": r"all selected pairs",
             "eta_0p0_0p6": r"both muons $|\eta|\in[0.0,0.6)$",
             "eta_0p6_1p2": r"both muons $|\eta|\in[0.6,1.2)$",
             "eta_1p2_1p8": r"both muons $|\eta|\in[1.2,1.8)$",
             "eta_1p8_2p4": r"both muons $|\eta|\in[1.8,2.4)$"}[cname]
    ax.set_title("Z peak: " + title, fontsize=10)
    ax.set_ylabel("Events / 0.5 GeV", fontsize=9)
    ax.set_ylim(bottom=0.0)
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    ax.tick_params(labelsize=8)

    good = yms > 0
    ratio = np.full_like(x, np.nan, dtype=float)
    rerr = np.full_like(x, np.nan, dtype=float)
    ratio[good] = yd[good] / yms[good]
    rerr[good] = np.sqrt(yd[good]) / yms[good]
    axr.axhline(1.0, color="grey", lw=0.8)
    axr.errorbar(x, ratio, yerr=rerr, fmt="o", ms=2.5, color="black",
                 elinewidth=0.7, capsize=0)
    axr.set_ylabel("data / MC", fontsize=8)
    axr.set_xlabel(r"$m_{\mu\mu}$ [GeV]", fontsize=9)
    axr.tick_params(labelsize=8)
    axr.set_xlim(FIT_LO, FIT_HI)
    axr.set_ylim(0.0, 2.0)

    txt = []
    if fit_d is not None and fit_d["converged"]:
        txt.append("data: $\\Delta$ = %.2f $\\pm$ %.2f GeV, $\\sigma$ = %.2f $\\pm$ %.2f GeV"
                   % (fit_d["gauss_shift_GeV"], fit_d["gauss_shift_err_GeV"],
                      fit_d["gauss_width_GeV"], fit_d["gauss_width_err_GeV"]))
    if fit_m is not None and fit_m["converged"]:
        txt.append("MC:   $\\Delta$ = %.2f $\\pm$ %.2f GeV, $\\sigma$ = %.2f $\\pm$ %.2f GeV"
                   % (fit_m["gauss_shift_GeV"], fit_m["gauss_shift_err_GeV"],
                      fit_m["gauss_width_GeV"], fit_m["gauss_width_err_GeV"]))
    if txt:
        ax.text(0.02, 0.98, "\n".join(txt), transform=ax.transAxes,
                fontsize=7, va="top", ha="left",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.5))
    fig.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return os.path.abspath(out_png), scale


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------
def demo():
    """Self-test: BW (x) Gauss kernel vs direct quadrature, then a 200k-event
    read probe that also exercises the entry_stop limit."""
    xs = np.array([-4.0, -2.0, -0.5, 0.0, 0.5, 2.0, 4.0])
    fine = np.linspace(-30.0, 30.0, 300001)
    dt = fine[1] - fine[0]
    bw = (_BW_HWHM / np.pi) / (fine * fine + _BW_HWHM * _BW_HWHM)
    for sig in (1.0, 2.0, 4.0):
        g = np.exp(-0.5 * ((xs[:, None] - fine[None, :]) / sig) ** 2) / (np.sqrt(2.0 * np.pi) * sig)
        direct = (bw[None, :] * g).sum(axis=1) * dt
        mine = shape_bw_gauss(xs + MZ, 0.0, sig)
        print("kernel check sig=%.1f  max|quadrature - shape| = %.3e (shape peak %.4f)"
              % (sig, float(np.max(np.abs(direct - mine))), float(mine.max())))
    for tag, path in (("data", DATA_DIMUON), ("mc", MC)):
        vals, meta = accumulate(path, 200_000, 200_000, tag)
        print(tag, meta)
        for c in CLASSES:
            v = vals[c]
            w = v[(v >= WIN_LO) & (v < WIN_HI)]
            print("   %-14s n_fit=%7d  n_win=%7d  med=%s" %
                  (c, v.size, w.size, None if w.size == 0 else round(float(np.median(w)), 3)))
        print(tag, "estimated full-file read time (s):",
              round(meta["elapsed_seconds"] * (61540413 if tag == "data" else 30458871)
                    / max(meta["events_read"], 1), 1))


def run(data_limit, mc_limit, step):
    t_all = time.time()
    print("reading data:", DATA_DIMUON, flush=True)
    mdata, meta_d = accumulate(DATA_DIMUON, data_limit, step, "data")
    print("reading MC:", MC, flush=True)
    mmc, meta_m = accumulate(MC, mc_limit, step, "mc")

    out = {
        "selection": {
            "muons": ("the two highest-pT reco muons of each event are taken first; "
                      "the pair is kept only if both muons have pT > 20 GeV, "
                      "|eta| < 2.4 and opposite charge (no fallback to lower-pT muons)"),
            "charge": "opposite sign",
            "pt_min_GeV": PT_MIN,
            "abs_eta_max": ETA_MAX,
            "id_or_isolation": "none (the data file has no ID/isolation branches)",
            "eta_bins_D4": ETA_EDGES.tolist(),
            "class_definition": ("eta_a_b: both muons inside |eta| bin [a,b); "
                                 "'all' keeps every selected pair, including pairs "
                                 "whose two muons are in different bins"),
            "mass": "m^2 = m1^2 + m2^2 + 2(E1 E2 - p1.p2), from Muon_{pt,eta,phi,mass}",
        },
        "data_events_read": meta_d["events_read"],
        "mc_events_read": meta_m["events_read"],
        "meta": {
            "script": os.path.abspath(__file__),
            "data_file": DATA_DIMUON,
            "mc_file": MC,
            "data_total_entries": 61540413,
            "mc_total_entries": 30458871,
            "data_events_read": meta_d["events_read"],
            "mc_events_read": meta_m["events_read"],
            "data_fraction_read": meta_d["events_read"] / 61540413.0,
            "data_read_prefix": bool(meta_d["events_read"] < 61540413),
            "data_read_note": ("first N events of the file (task book V6.5 allows "
                               "the first 2e7); selection applied to the prefix only"),
            "chunk_size": int(step),
            "seed": int(SEED),
            "elapsed_seconds_data": meta_d["elapsed_seconds"],
            "elapsed_seconds_mc": meta_m["elapsed_seconds"],
            "elapsed_seconds_total": round(time.time() - t_all, 1),
            "versions": versions(),
        },
        "counts": {
            "data_events_with_2mu": meta_d["events_with_2mu"],
            "data_pairs_passed": meta_d["pairs_passed"],
            "mc_events_with_2mu": meta_m["events_with_2mu"],
            "mc_pairs_passed": meta_m["pairs_passed"],
        },
        "fit_model": ("BW(91.1876,2.4952) (x) Gauss + linear bkg, window 76-106 GeV; "
                      "M_Z and Gamma_Z fixed to PDG 2024, Gaussian shift and width free"),
        "caveats": [
            "MC is a single DYJetsToLL sample; the data are all processes in the "
            "2012 DoubleMu trigger stream. The comparison is not like-for-like in "
            "physics content.",
            "No trigger, ID, isolation or scale-factor corrections are applied to "
            "either side (description only, no correction).",
            "MC is not luminosity-normalised; the plots scale MC to data for display, "
            "the fits use raw counts.",
            "The fitted Gaussian width absorbs detector resolution and any "
            "data/MC lineshape difference; it is not a calibrated resolution.",
            "Fit parameter errors are the statistical errors from the covariance "
            "matrix only. Where chi2/ndf is far above 1 the model mismatch "
            "dominates, so these errors are not total uncertainties.",
            "The BW (x) Gauss model is an effective description: the physical Z "
            "line shape (ISR/FSR, energy-dependent width) is not exact, so the "
            "chi2/ndf is dominated by model mismatch at this statistics.",
        ],
        "classes": {},
        "plots": {},
    }
    if out["meta"]["data_events_read"] == 61540413:
        out["meta"]["data_read_prefix"] = False
        out["meta"]["data_read_note"] = "all entries of the file were read"

    for c in CLASSES:
        md, mm = mdata[c], mmc[c]
        res, wd_d, wd_m = class_stats(md, mm)
        fd, _, popt_d = fit_mass(md)
        fm, _, popt_m = fit_mass(mm)
        res["fit_data"] = fd
        res["fit_mc"] = fm
        if fd.get("gauss_shift_GeV") is not None and fm.get("gauss_shift_GeV") is not None:
            res["fit_compare"] = {
                "gauss_shift_diff_GeV": fd["gauss_shift_GeV"] - fm["gauss_shift_GeV"],
                "gauss_width_data_over_mc": fd["gauss_width_GeV"] / fm["gauss_width_GeV"],
                "note": ("Gaussian centre difference (data - MC) and width ratio; "
                         "statistical errors only, see caveats"),
            }
        edges = np.arange(FIT_LO, FIT_HI + 0.5 * BIN_W, BIN_W)
        yd, _ = np.histogram(md, bins=edges)
        ym, _ = np.histogram(mm, bins=edges)
        res["hist"] = {
            "bin_edges_GeV": edges.tolist(),
            "bin_centers_GeV": (0.5 * (edges[1:] + edges[:-1])).tolist(),
            "data": yd.tolist(),
            "mc": ym.tolist(),
            "note": "counts per 0.5 GeV bin in 76-106 GeV, same selection as the fits",
        }
        png = os.path.join(VERIFY, "V6_zpeak_%s.png" % c)
        abspath, scale = make_plot(c, md, mm, fd, fm, popt_d, popt_m,
                                   meta_d["events_read"], png)
        res["plot"] = {"path": abspath, "mc_scaled_to_data_factor": scale,
                       "note": "display only: MC histogram and MC fit curve multiplied by this factor"}
        out["classes"][c] = res
        out["plots"][c] = abspath
        print("class %-14s done  med d/mc=%s/%s  s68 d/mc=%s/%s  fit conv d/mc=%s/%s"
              % (c, res["median_data"], res["median_mc"], res["sigma68_data"],
                 res["sigma68_mc"], fd["converged"], fm["converged"]), flush=True)

    path = dump(out, "V6_zpeak_data_vs_mc.json")
    print("wrote", path, "in", out["meta"]["elapsed_seconds_total"], "s")


def versions():
    import awkward as _ak
    import matplotlib as _mpl
    import scipy as _sp
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "uproot": uproot.__version__, "awkward": _ak.__version__,
            "scipy": _sp.__version__, "matplotlib": _mpl.__version__}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", nargs="?", default="run", choices=["probe", "run"])
    ap.add_argument("--data-limit", type=int, default=None,
                    help="read only the first N data events (default: whole file)")
    ap.add_argument("--mc-limit", type=int, default=None)
    ap.add_argument("--step", type=int, default=2_000_000)
    args = ap.parse_args()
    if args.mode == "probe":
        demo()
    else:
        run(args.data_limit, args.mc_limit, args.step)


if __name__ == "__main__":
    main()
