"""Measure the resonance anchors from the REAL CMS open data.

This is the project's only authoritative source of detector-response numbers:
everything the synthetic detector later claims must be traceable to this file.

Produces
  work/hists/anchor_mass_hists.npz     3-D histograms (m, |eta|_pair, pt_pair)
  results/anchoring/summary.json       fitted peak parameters per slice
  stdout                               printable tables + peak diagnostics

Fit model  (corrected: the code has used a QUADRATIC background since the
linear one was found to bias the Z peak by -0.42%; the docstring had gone stale)
  * Gaussian core + QUADRATIC background for J/psi, psi(2S), Upsilon.
  * Voigt profile + QUADRATIC background for the Z, whose natural width is not
    negligible; the Voigt fit separates the Gaussian part explicitly.
  * A non-parametric cross-check (sideband-subtracted central width, flat
    background from the median of the declared sidebands) is always reported
    next to the fit so that a bad fit cannot silently define the answer.

Honest caveats written into the output
  * The DoubleMu ntuple has NO isolation variable, so combinatorial pairs from
    high-multiplicity events dominate the background. Optionally restricting to
    nMuon == 2 suppresses this; both variants are reported.
  * The quadratic background is a local approximation; any residual curvature
    inflates the reported tail fraction, and the fitted background absorbs part
    of the Breit-Wigner tail for the Z (measured: 2.66e6 of 3.02e6 events).
  * For the Z the natural width is folded into the measurement and is NOT
    deconvolved (only separated additively by the Voigt parametrisation).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special

from otus_core.physics import RESONANCES

ROOT = Path(__file__).resolve().parents[1]
DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
HIST_OUT = Path(r"D:\otus_program_data\dimuon_anchor\hists")
RES_OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring"

PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])

REGIONS = {
    "jpsi":  dict(m_edges=np.arange(2.55, 3.60, 0.0005), fit=(2.60, 3.55),
                  sb=((2.60, 2.85), (3.30, 3.55)), natural=0.0),
    "psi2s": dict(m_edges=np.arange(3.45, 4.10, 0.0010), fit=(3.50, 4.05),
                  sb=((3.50, 3.60), (3.80, 4.05)), natural=0.0),
    "ups1s": dict(m_edges=np.arange(9.00, 9.92, 0.0010), fit=(9.10, 9.86),
                  sb=((9.10, 9.25), (9.65, 9.86)), natural=0.0),
    "ups2s": dict(m_edges=np.arange(9.90, 10.22, 0.0010), fit=(9.92, 10.18),
                  sb=((9.92, 10.00), (10.10, 10.18)), natural=0.0),
    "z":     dict(m_edges=np.arange(72.0, 112.0, 0.02), fit=(76.0, 106.0),
                  sb=((76.0, 82.0), (100.0, 106.0)), natural=2.4952),
}
M_LO = {k: v["m_edges"][0] for k, v in REGIONS.items()}
M_HI = {k: v["m_edges"][-1] for k, v in REGIONS.items()}

FIT_ERRORS: list[str] = []


# --------------------------------------------------------------------------- #
# fit models: x0 is a captured constant, never a fitted parameter
# --------------------------------------------------------------------------- #
def gauss_model(x0, kind="gauss"):
    """Peak + *quadratic* background.

    A quadratic continuum is required: under the Z the Drell-Yan spectrum falls
    steeply enough that a linear background biases the fitted peak position down
    by several hundred MeV (measured: -0.42% with a linear model).
    """
    if kind == "voigt":
        def f(x, A, mu, sig, gam, b0, b1, b2):
            d = x - x0
            return (A * special.voigt_profile(x - mu, sig, gam)
                    + b0 + b1 * d + b2 * d * d)
        return f
    def f(x, A, mu, sig, b0, b1, b2):
        d = x - x0
        return (A * np.exp(-0.5 * ((x - mu) / sig) ** 2)
                + b0 + b1 * d + b2 * d * d)
    return f


def sideband_width(centers, counts, sb, frac=0.3415):
    """Non-parametric central width with a flat sideband background subtracted."""
    bkg_density = np.concatenate([
        counts[(centers >= lo) & (centers < hi)] for lo, hi in sb
    ])
    if bkg_density.size == 0:
        return None
    b = float(np.median(bkg_density))
    sig_data = np.clip(counts - b, 0.0, None)
    tot = sig_data.sum()
    if tot <= 0:
        return None
    cdf = np.cumsum(sig_data) / tot
    lo_q = np.interp(0.5 - frac / 2, cdf, centers)
    hi_q = np.interp(0.5 + frac / 2, cdf, centers)
    med = np.interp(0.5, cdf, centers)
    return {"median": float(med), "half_width": float(0.5 * (hi_q - lo_q)),
            "bkg_per_bin": b, "signal_yield": float(tot)}


def fit_slice(counts, centers, spec, kind="gauss", tag="", pdg=None):
    lo, hi = spec["fit"]
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = counts[m].astype(np.float64)
    binw = float(centers[1] - centers[0])
    res = {"n_window": float(y.sum())}
    if y.sum() < 500:
        res["fit"] = None
        return res
    x0 = float(np.mean(x))
    f = gauss_model(x0, kind)
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    if kind == "voigt":
        p0 = [peak, float(x[np.argmax(y)]), 1.0, 1.2, base, 0.0, 0.0]
        bnd = ([0.0, lo, 0.05, 0.05, 0.0, -np.inf, -np.inf],
               [np.inf, hi, 15.0, 25.0, np.inf, np.inf, np.inf])
    else:
        width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
        p0 = [peak, float(x[np.argmax(y)]), width_guess, base, 0.0, 0.0]
        bnd = ([0.0, lo, 0.0005, 0.0, -np.inf, -np.inf],
               [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
    try:
        popt, pcov = optimize.curve_fit(f, x, y, p0=p0, bounds=bnd, maxfev=200000)
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    except Exception as e:  # noqa: BLE001 - record, never swallow silently
        FIT_ERRORS.append(f"{tag}: {type(e).__name__}: {e}")
        res["fit"] = None
    else:
        A, mu = float(popt[0]), float(popt[1])
        if kind == "voigt":
            sig, gam, sig_err = float(popt[2]), float(popt[3]), float(perr[2])
        else:
            sig, gam, sig_err = float(popt[2]), 0.0, float(perr[2])
        # background-subtracted tail fraction beyond +-3 sigma
        if kind == "voigt":
            core = A * special.voigt_profile(x - mu, sig, max(gam, 1e-6))
        else:
            core = A * np.exp(-0.5 * ((x - mu) / sig) ** 2)
        sig_data = y - (f(x, *popt) - core)
        inside = np.abs(x - mu) <= 3.0 * sig
        ni, no = sig_data[inside].sum(), sig_data[~inside].sum()
        if kind == "voigt":
            # Numerically integrate the Voigt line shape over the fitted window.
            # The Gaussian closed form below does not describe a Lorentzian core.
            yield_events = integrate.quad(
                lambda xx: A * special.voigt_profile(xx - mu, sig, max(gam, 1e-6)),
                lo, hi, limit=200)[0] / binw
        else:
            yield_events = A * sig * np.sqrt(2.0 * np.pi) / binw  # peak integral, counts
        res["fit"] = {
            "mu": mu, "mu_err": float(perr[1]),
            "sigma": sig, "sigma_err": sig_err, "gamma": gam,
            "rel_sigma": sig / mu if mu else float("nan"),
            "amplitude": A, "yield_events": float(yield_events),
            "tail_frac_3sig": float(no / ni) if ni > 0 else float("nan"),
        }
        # quality verdict: reject slices where the fit ran away
        q = {}
        q["rel_sigma_err_ok"] = bool(sig_err / sig < 0.25) if sig > 0 else False
        q["yield_ok"] = bool(yield_events > 200.0)
        if pdg is not None:
            q["mu_pdg_ok"] = bool(abs(mu - pdg) < max(6.0 * float(perr[1]), 0.004 * pdg))
        q["tail_sane"] = bool(np.isfinite(res["fit"]["tail_frac_3sig"])
                              and -0.6 < res["fit"]["tail_frac_3sig"] < 3.0)
        res["quality"] = q
        res["usable"] = all(q.values()) if pdg is not None else all(
            [q["rel_sigma_err_ok"], q["yield_ok"], q["tail_sane"]])
    res["sideband"] = sideband_width(centers[m], y, spec["sb"])
    return res


def main() -> int:
    use_nmu = "--nmuon2" in sys.argv
    # EVENT-LEVEL SPLIT: assign whole events to train/test by a stable hash of the
    # event id, so no event can contribute pairs to both halves. This is what an
    # independent test requires when one event yields several dimuon pairs.
    split = "all"
    for a in sys.argv[1:]:
        if a.startswith("--split="):
            split = a.split("=", 1)[1]
    assert split in ("all", "train", "test"), split
    t0 = time.time()
    shards = sorted(DSET.glob("part-*.npz"))
    if not shards:
        print("no shards found; run code/make_pairs.py first", file=sys.stderr)
        return 1
    print(f"reading {len(shards)} shards from {DSET}"
          f"   selection: {'nMuon==2' if use_nmu else 'all multiplicities'}")

    n_m = {k: len(v["m_edges"]) - 1 for k, v in REGIONS.items()}
    hists = {k: np.zeros((n_m[k], len(ETA_EDGES) - 1, len(PT_EDGES) - 1), dtype=np.int64)
             for k in REGIONS}
    n_tot = 0

    for sh in shards:
        with np.load(sh) as z:
            m = z["m"]
            pt1, pt2 = z["pt1"].astype(np.float64), z["pt2"].astype(np.float64)
            e1, e2 = z["eta1"].astype(np.float64), z["eta2"].astype(np.float64)
            nmu = z["nMuon"]
            eid_all = z["event_id"]
        if use_nmu:
            keep0 = nmu == 2
            m = m[keep0]
            pt1, pt2, e1, e2 = pt1[keep0], pt2[keep0], e1[keep0], e2[keep0]
        if split != "all":
            eid = eid_all
            if use_nmu:
                eid = eid[keep0]
            want_train = split == "train"
            keep_s = ((eid % 2) == 0) == want_train
            m = m[keep_s]
            pt1, pt2, e1, e2 = (pt1[keep_s], pt2[keep_s], e1[keep_s], e2[keep_s])
        n_tot += m.size
        abseta = 0.5 * (np.abs(e1) + np.abs(e2))
        apt = 0.5 * (pt1 + pt2)
        ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1,
                     0, len(ETA_EDGES) - 2)
        ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1,
                     0, len(PT_EDGES) - 2)
        for k, spec in REGIONS.items():
            sel = (m >= M_LO[k]) & (m < M_HI[k])
            if not sel.any():
                continue
            im = np.searchsorted(spec["m_edges"], m[sel], side="right") - 1
            ok = (im >= 0) & (im < n_m[k])
            np.add.at(hists[k], (im[ok], ie[sel][ok], ip[sel][ok]), 1)

    print(f"pairs used: {n_tot:,}   read wall={time.time()-t0:.0f}s")

    HIST_OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_nmu2" if use_nmu else ""
    if split != "all":
        suffix = f"_{split}"
    np.savez_compressed(HIST_OUT / f"anchor_mass_hists{suffix}.npz",
                        **{f"h_{k}": v for k, v in hists.items()},
                        eta_edges=ETA_EDGES, pt_edges=PT_EDGES,
                        **{f"m_edges_{k}": v["m_edges"] for k, v in REGIONS.items()})

    RES_OUT.mkdir(parents=True, exist_ok=True)
    summary = {"n_pairs": int(n_tot), "selection": "nMuon==2" if use_nmu else "all",
               "pt_edges": PT_EDGES.tolist(), "eta_edges": ETA_EDGES.tolist(),
               "regions": {}}

    for k, spec in REGIONS.items():
        edges = spec["m_edges"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        kind = "voigt" if k == "z" else "gauss"
        tot = hists[k].sum(axis=(1, 2))
        print(f"\n=== {k}  (inclusive)  n_in_window={tot.sum():,}  model={kind}")
        incl = fit_slice(tot, centers, spec, kind=kind, tag=f"{k}/inclusive",
                         pdg=RESONANCES[k].mass)
        # peak-region diagnostic: raw counts around the nominal mass
        nom = RESONANCES[k].mass
        near = np.abs(centers - nom) < (6 * (0.002 if k != "z" else 0.6))
        pk = np.flatnonzero(near)
        if pk.size:
            step = max(1, pk.size // 24)
            print("   raw counts near nominal mass:")
            for i in pk[::step]:
                print(f"      {centers[i]:9.3f}  {tot[i]:>9,}  "
                      + "#" * max(0, int(np.log10(max(tot[i], 1)) * 3) - 12))
        if incl.get("fit"):
            f_ = incl["fit"]
            print(f"   FIT   mu = {f_['mu']:10.5f} +- {f_['mu_err']:.5f} GeV")
            print(f"         sigma = {f_['sigma']*1000:9.2f} +- {f_['sigma_err']*1000:.2f} MeV"
                  f"   (rel {f_['rel_sigma']*100:.4f}%)")
            if kind == "voigt":
                print(f"         gamma = {f_['gamma']*1000:9.1f} MeV (natural/Lorentzian part)")
            print(f"         tail(>3sig) = {f_['tail_frac_3sig']*100:.2f}%")
        else:
            print("   FIT   failed (see errors)")
        if incl.get("sideband"):
            sb = incl["sideband"]
            print(f"   SBAND median = {sb['median']:10.5f} GeV  half-width(68.3%) = "
                  f"{sb['half_width']*1000:.2f} MeV  signal_yield = {sb['signal_yield']:,.0f}")
        if incl.get("quality"):
            print(f"   QUALITY {incl['quality']}  -> usable={incl.get('usable')}")
        if incl.get("fit"):
            print(f"   SCALE  mu/PDG - 1 = "
                  f"{(incl['fit']['mu']/RESONANCES[k].mass - 1.0)*100:+.4f}%")
        slices = []
        for ie in range(len(ETA_EDGES) - 1):
            for ip in range(len(PT_EDGES) - 1):
                stot = hists[k][:, ie, ip]
                if stot.sum() < 5000:
                    continue
                r = fit_slice(stot, centers, spec, kind=kind,
                              tag=f"{k}/eta{ie}pt{ip}", pdg=RESONANCES[k].mass)
                if not r.get("fit"):
                    continue
                r.update({"abseta": [float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1])],
                          "apt": [float(PT_EDGES[ip]), float(PT_EDGES[ip + 1])]})
                slices.append(r)
        summary["regions"][k] = {"inclusive": incl,
                                 "natural_width": spec["natural"], "slices": slices}
        if slices:
            n_use = sum(1 for r in slices if r.get("usable"))
            print(f"   slices (|eta| x pT):  {'abseta':>11s} {'apt':>13s} {'n':>10s} "
                  f"{'mu':>9s} {'sigma[MeV]':>11s} {'rel%':>8s} {'tail%':>7s}  ok")
            for r in slices:
                f_ = r["fit"]
                print(f"   {'':20s}{r['abseta'][0]:.1f}-{r['abseta'][1]:.1f}  "
                      f"{r['apt'][0]:5.1f}-{r['apt'][1]:6.1f} {int(r['n_window']):>10,} "
                      f"{f_['mu']:9.3f} {f_['sigma']*1000:11.2f} "
                      f"{f_['rel_sigma']*100:8.3f} {f_['tail_frac_3sig']*100:7.2f}"
                      f"  {'Y' if r.get('usable') else 'n'}")
            print(f"   usable slices: {n_use}/{len(slices)}")
            summary["regions"][k]["n_usable_slices"] = n_use

    if FIT_ERRORS:
        print(f"\nfit errors ({len(FIT_ERRORS)}):")
        for e in FIT_ERRORS[:25]:
            print("   " + e)
    summary["fit_errors"] = FIT_ERRORS[:100]
    (RES_OUT / f"summary{suffix}.json").write_text(json.dumps(summary, indent=1),
                                                   encoding="utf-8")
    print(f"\nwrote {RES_OUT / f'summary{suffix}.json'}")
    print(f"wrote {HIST_OUT / f'anchor_mass_hists{suffix}.npz'}")
    print(f"total wall {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
