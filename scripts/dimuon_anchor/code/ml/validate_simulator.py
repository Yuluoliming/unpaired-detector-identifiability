"""Validate the fast simulator against real CMS data without any truth sample.

Runs the two truth-free closure tests described in code/ml/fastsim.py and writes
results/ml/simulator_validation.json plus results/ml/simulator_closure.png.

  Test A  mass-constrained closure: rescale real pairs to the PDG mass, push
          through the simulator, and require the resulting mass spectrum to
          reproduce the observed one.
  Test B  double-application: push the *reconstructed* muons through the
          simulator again; independent errors must add in quadrature, so the
          peak width must grow by about sqrt(2).

Both are approximations, not proofs. They are stated as such in the output.

Run:  python code/ml/validate_simulator.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from otus_core import RESONANCES  # noqa: E402
from ml.fastsim import FastSimulator, pair_mass, scale_to_mass  # noqa: E402

DSET = Path(r"D:\otus_program_data\dimuon_anchor\datasets") / "dimuon_pairs_v1"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_all3.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"

WINDOWS = {"jpsi": (2.85, 3.35), "psi2s": (3.50, 3.88),
           "ups1s": (9.25, 9.68), "z": (80.0, 102.0)}
MAX_PAIRS = {"jpsi": 300_000, "psi2s": 200_000, "ups1s": 200_000, "z": 300_000}


def load_real(region: str) -> dict:
    lo, hi = WINDOWS[region]
    cap = MAX_PAIRS[region]
    acc = {"pt1": [], "eta1": [], "phi1": [], "q1": [],
           "pt2": [], "eta2": [], "phi2": [], "q2": [], "m": []}
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= lo) & (m <= hi)
            if not sel.any():
                continue
            for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2"):
                acc[k].append(z[k][sel].astype(np.float64))
            acc["m"].append(m[sel])
            tot += int(sel.sum())
        if tot >= cap:
            break
    out = {k: np.concatenate(v)[:cap] for k, v in acc.items()}
    return out


def core_halfwidth(m, frac=0.3415):
    a, b = np.quantile(m, [0.5 - frac / 2, 0.5 + frac / 2])
    return float(0.5 * (b - a))


def bgsub_spectrum(m, edges, outer_frac=0.35):
    """Histogram with a linear background fitted on the outer bins and removed."""
    h, _ = np.histogram(m, bins=edges)
    h = h.astype(np.float64)
    xs = 0.5 * (edges[:-1] + edges[1:])
    nb = h.size
    k = max(3, int(outer_frac * nb))
    if nb <= 2 * k:
        return h, xs
    mask = np.zeros(nb, dtype=bool)
    mask[:k] = True
    mask[-k:] = True
    coef = np.polyfit(xs[mask], h[mask], 1)
    sig = np.clip(h - np.polyval(coef, xs), 0.0, None)
    return sig, xs


def hist_halfwidth(sig, xs, frac=0.3415):
    tot = sig.sum()
    if tot <= 0:
        return float("nan")
    cdf = np.cumsum(sig) / tot
    lo = np.interp(0.5 - frac / 2, cdf, xs)
    hi = np.interp(0.5 + frac / 2, cdf, xs)
    return float(0.5 * (hi - lo))


def hist_ks(p, q):
    """KS distance between two normalised histogram shapes."""
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    return float(np.max(np.abs(np.cumsum(p) - np.cumsum(q))))


def hist_w1(p, q, xs):
    p = p / max(p.sum(), 1e-12)
    q = q / max(q.sum(), 1e-12)
    return float(np.abs(np.cumsum(p) - np.cumsum(q)).sum() * (xs[1] - xs[0]))


def compare(real_m, sim_m, m0):
    """Background-aware shape agreement between two mass samples.

    Both samples are put through the SAME pipeline: histogram, linear
    background removed from the outer 35% of bins, then quantile widths and
    distribution distances measured on the background-subtracted shapes.
    Using a raw quantile width on the real data (which carries a large
    combinatorial background) against a background-free simulation biases the
    real width low and inflates every ratio -- that mistake was made once.
    """
    w0 = m0 * 0.10                       # generous window: 10% of the mass
    edges = np.linspace(m0 - w0, m0 + w0, 121)
    hr, xs = bgsub_spectrum(real_m, edges)
    hs, _ = bgsub_spectrum(sim_m, edges)
    sr = hist_halfwidth(hr, xs)
    ss = hist_halfwidth(hs, xs)
    return {
        "sigma_real_MeV": sr * 1000.0,
        "sigma_sim_MeV": ss * 1000.0,
        "sigma_ratio": ss / sr if sr else float("nan"),
        "ks_shape": hist_ks(hr, hs),
        "w1_over_width": hist_w1(hr, hs, xs) / (2 * sr) if sr else float("nan"),
        "real_signal_bins": float(hr.sum()),
        "sim_signal_bins": float(hs.sum()),
    }


def fit_gauss_bg_counts(counts, centers, lo, hi):
    """Gaussian + quadratic background fit -> sigma.

    This is the SAME estimator used to measure the anchors in
    code/measure_anchor.py, which is the point: a validation metric that uses a
    different estimator than the calibration cannot distinguish model error from
    estimator bias. Two earlier versions of this file got exactly that wrong.
    """
    from scipy import optimize
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = counts[m].astype(np.float64)
    if y.sum() < 500:
        return None
    x0 = float(np.mean(x))
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    width = max(0.005, 0.02 * (hi - lo) / 2.0)

    def model(xx, A, mu, sig, b0, b1, b2):
        d = xx - x0
        return A * np.exp(-0.5 * ((xx - mu) / sig) ** 2) + b0 + b1 * d + b2 * d * d

    p0 = [peak, float(x[np.argmax(y)]), width, base, 0.0, 0.0]
    bnd = ([0.0, lo, 1e-4, 0.0, -np.inf, -np.inf],
           [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
    try:
        popt, pcov = optimize.curve_fit(model, x, y, p0=p0, bounds=bnd, maxfev=200000)
    except Exception:
        return None
    return {"sigma": float(popt[2]), "mu": float(popt[1]),
            "sigma_err": float(np.sqrt(max(pcov[2, 2], 0.0))),
            "amplitude": float(popt[0])}


def fit_based_closure(real_m, sim_m, m0, window_frac=0.10):
    """Test C: fit the real and the background-matched simulated spectra identically.

    The simulation is background-free, so a flat background whose per-bin level
    equals the data's sideband level is injected before fitting. Both spectra
    then pass through the same Gaussian + quadratic background fit, and the
    sigma ratio is compared with the sqrt(2) expectation of the double-smearing
    construction.
    """
    w0 = window_frac * m0
    lo, hi = m0 - w0, m0 + w0
    edges = np.linspace(lo, hi, 161)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd = np.histogram(real_m, bins=edges)[0].astype(np.float64)
    hs = np.histogram(sim_m, bins=edges)[0].astype(np.float64)
    nb = hd.size
    k = max(3, nb // 5)
    bkg = float(np.median(np.r_[hd[:k], hd[-k:]]))
    fd = fit_gauss_bg_counts(hd, centers, lo, hi)
    if fd is None:
        return None
    binw = centers[1] - centers[0]
    data_signal = fd["amplitude"] * fd["sigma"] * np.sqrt(2 * np.pi) / binw
    hs = hs * (data_signal / max(hs.sum(), 1.0)) + bkg
    fs = fit_gauss_bg_counts(hs, centers, lo, hi)
    if fs is None:
        return None
    return {"sigma_real_MeV": fd["sigma"] * 1000.0,
            "sigma_sim_MeV": fs["sigma"] * 1000.0,
            "sigma_ratio": fs["sigma"] / fd["sigma"] if fd["sigma"] else float("nan"),
            "sigma_err_real_MeV": fd["sigma_err"] * 1000.0,
            "sigma_err_sim_MeV": fs["sigma_err"] * 1000.0,
            "mu_real": fd["mu"], "mu_sim": fs["mu"],
            "bkg_level_per_bin": bkg, "n_bins": int(nb)}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT))
    args = ap.parse_args()
    ck = Path(args.ckpt)
    OUT.mkdir(parents=True, exist_ok=True)
    sim = FastSimulator(ck, device="cpu", seed=1234)
    print(f"loaded {ck.name}")

    report = {"checkpoint": ck.name, "regions": {}, "tests": {}}

    # ---------------- Test A: mass-constrained closure ---------------------
    print("\n" + "=" * 84)
    print("TEST A â€” mass-constrained closure.")
    print("  The truth proxy is built from RECONSTRUCTED muons rescaled to the PDG")
    print("  mass, so the individual muons are still smeared once. Pushing it")
    print("  through R adds a second, independent smearing => the EXPECTED sigma")
    print("  ratio is sqrt(2) = 1.414, NOT 1.0. Ratios well above 1.414 mean the")
    print("  learned resolution is too wide; well below mean it is too narrow.")
    print(f"{'region':7s} {'n':>9s} {'sig_real':>10s} {'sig_sim':>10s} "
          f"{'ratio':>7s} {'/sqrt2':>8s} {'KS':>7s} {'w1/width':>9s}")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), dpi=130)
    for ax, region in zip(axes, ["jpsi", "psi2s", "ups1s", "z"]):
        d = load_real(region)
        m0 = RESONANCES[region].mass
        tp1, tp2 = scale_to_mass(d["pt1"], d["eta1"], d["phi1"],
                                 d["pt2"], d["eta2"], d["phi2"], m0)
        r = sim.dimuon(tp1, d["eta1"], d["phi1"], d["q1"],
                       tp2, d["eta2"], d["phi2"], d["q2"])
        cmp = compare(d["m"], r["m"], m0)
        cmp["ratio_over_sqrt2"] = cmp["sigma_ratio"] / np.sqrt(2.0)
        report["regions"][region] = {"n_pairs": int(d["m"].size), **cmp}
        print(f"{region:7s} {d['m'].size:>9,} {cmp['sigma_real_MeV']:>10.2f} "
              f"{cmp['sigma_sim_MeV']:>10.2f} {cmp['sigma_ratio']:>7.3f} "
              f"{cmp['ratio_over_sqrt2']:>8.3f} {cmp['ks_shape']:>7.4f} "
              f"{cmp['w1_over_width']:>9.4f}")
        # figure: background-subtracted shapes on the same binning
        w0 = 0.10 * m0
        edges = np.linspace(m0 - w0, m0 + w0, 121)
        hr, xs = bgsub_spectrum(d["m"], edges)
        hs, _ = bgsub_spectrum(r["m"], edges)
        ax.step(xs, hr / max(hr.sum(), 1), where="mid", lw=1.5, label="real data")
        ax.step(xs, hs / max(hs.sum(), 1), where="mid", lw=1.5, label="simulator")
        ax.set_title(f"{region}:  $\\sigma_{{sim}}/\\sigma_{{data}}$ = "
                     f"{cmp['sigma_ratio']:.2f}  (expect {np.sqrt(2):.2f})", fontsize=9)
        ax.set_xlabel("$m_{\\mu\\mu}$ [GeV]")
        ax.set_ylabel("normalised (bkg-subtracted)")
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
    fig.suptitle("Test A â€” mass-constrained closure, background-subtracted shapes "
                 "(simulator expects sqrt(2) widening; no truth, no MC)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "simulator_closure.png")
    print(f"wrote {OUT/'simulator_closure.png'}")

    # ---------------- Test B: double application --------------------------
    print("\n" + "=" * 84)
    print("TEST B â€” double application, background-subtracted (expected ratio sqrt 2)")
    print(f"{'region':7s} {'sig_1pass':>10s} {'sig_2pass':>10s} {'ratio':>7s} "
          f"{'sqrt2':>7s} {'implied/sig1':>13s}")
    tb = {}
    for region in ["jpsi", "psi2s", "ups1s", "z"]:
        d = load_real(region)
        m0 = RESONANCES[region].mass
        r = sim.dimuon(d["pt1"], d["eta1"], d["phi1"], d["q1"],
                       d["pt2"], d["eta2"], d["phi2"], d["q2"])
        edges = np.linspace(m0 - 0.10 * m0, m0 + 0.10 * m0, 121)
        hr, xs = bgsub_spectrum(d["m"], edges)
        hs, _ = bgsub_spectrum(r["m"], edges)
        s1 = hist_halfwidth(hr, xs)
        s2 = hist_halfwidth(hs, xs)
        ratio = s2 / s1
        implied = np.sqrt(max(s2 * s2 - s1 * s1, 1e-18)) / s1
        tb[region] = {"sigma_1pass_MeV": s1 * 1000, "sigma_2pass_MeV": s2 * 1000,
                      "ratio": ratio, "sqrt2": float(np.sqrt(2.0)),
                      "implied_model_sigma_over_data": float(implied)}
        print(f"{region:7s} {s1*1000:>10.2f} {s2*1000:>10.2f} {ratio:>7.3f} "
              f"{np.sqrt(2.0):>10.3f} {implied:>13.3f}")
    report["tests"]["double_application"] = tb

    # ---------------- throughput ------------------------------------------
    bench = sim.benchmark(1_000_000)
    report["throughput"] = bench
    print("\n" + "=" * 84)
    print(f"throughput: {bench['muons_per_s']/1e6:.2f} M muons/s  "
          f"({bench['pairs_per_s']/1e6:.2f} M pairs/s)  wall={bench['wall_s']:.2f}s "
          f"for {bench['n_muons']:,} muons")
    print("NOTE: no Geant4/Delphes reference exists in this environment, so no")
    print("      speed-up factor can be quoted. Only absolute throughput is measured.")

    # ---------------- Test C: estimator-matched fit closure ----------------
    print("\n" + "=" * 84)
    print("TEST C — PRIMARY TEST: identical Gaussian+background fit on data and on")
    print("  background-matched simulation (same estimator as the calibration).")
    print("  Expectation is still sqrt(2) because the truth proxy is reco-derived.")
    print(f"{'region':7s} {'sig_real':>10s} {'sig_sim':>10s} {'ratio':>7s} "
          f"{'/sqrt2':>8s} {'bkg/bin':>9s} {'mu_real':>10s} {'mu_sim':>10s}")
    tc = {}
    fig2, axes2 = plt.subplots(1, 4, figsize=(18, 4.2), dpi=130)
    for ax, region in zip(axes2, ["jpsi", "psi2s", "ups1s", "z"]):
        d = load_real(region)
        m0 = RESONANCES[region].mass
        tp1, tp2 = scale_to_mass(d["pt1"], d["eta1"], d["phi1"],
                                 d["pt2"], d["eta2"], d["phi2"], m0)
        r = sim.dimuon(tp1, d["eta1"], d["phi1"], d["q1"],
                       tp2, d["eta2"], d["phi2"], d["q2"])
        c3 = fit_based_closure(d["m"], r["m"], m0)
        if c3 is None:
            print(f"{region:7s} fit failed")
            continue
        c3["ratio_over_sqrt2"] = c3["sigma_ratio"] / np.sqrt(2.0)
        tc[region] = c3
        print(f"{region:7s} {c3['sigma_real_MeV']:>10.2f} {c3['sigma_sim_MeV']:>10.2f} "
              f"{c3['sigma_ratio']:>7.3f} {c3['ratio_over_sqrt2']:>8.3f} "
              f"{c3['bkg_level_per_bin']:>9.0f} {c3['mu_real']:>10.4f} "
              f"{c3['mu_sim']:>10.4f}")
        w0 = 0.10 * m0
        edges = np.linspace(m0 - w0, m0 + w0, 121)
        xs = 0.5 * (edges[:-1] + edges[1:])
        hd = np.histogram(d["m"], bins=edges)[0]
        hs = np.histogram(r["m"], bins=edges)[0].astype(float)
        nb = hd.size
        k = max(3, nb // 5)
        bkg = float(np.median(np.r_[hd[:k], hd[-k:]]))
        binw = xs[1] - xs[0]
        amp = c3["sigma_real_MeV"] / 1000.0
        # rescale the simulation to the data's peak height for the plot only
        scale = max(hd.max() - bkg, 1.0) / max(hs.max(), 1.0)
        ax.step(xs, hd, where="mid", lw=1.3, label="real data")
        ax.step(xs, hs * scale + bkg, where="mid", lw=1.3, label="simulator")
        ax.axhline(bkg, ls=":", lw=1, color="grey")
        ax.set_title(f"{region}:  ratio {c3['sigma_ratio']:.2f} "
                     f"(/{np.sqrt(2):.2f} = {c3['ratio_over_sqrt2']:.2f})", fontsize=9)
        ax.set_xlabel("$m_{\\mu\\mu}$ [GeV]")
        ax.set_ylabel("events / bin")
        ax.legend(fontsize=8)
        ax.tick_params(labelsize=8)
    fig2.suptitle("Test C (primary) — identical Gaussian+bkg fit on data and "
                  "background-matched simulator", fontsize=12)
    fig2.tight_layout()
    fig2.savefig(OUT / "simulator_closure_fit.png")
    print(f"wrote {OUT/'simulator_closure_fit.png'}")
    report["tests"]["fit_based_closure"] = tc

    report["honest_boundaries"] = [
        "Test A truth proxy inherits the observed kinematics; it removes the detector mass shift but is not an independent truth sample.",
        "Test B assumes the two smearing passes are statistically independent.",
        "Per-muon marginal response: event-level common-mode fluctuations are not modelled.",
        "Acceptance/efficiency, isolation and trigger are not modelled; only the momentum response is.",
        "No Oracle: these are candidate closure results with an evidence chain, not independent acceptance.",
    ]
    (OUT / "simulator_validation.json").write_text(json.dumps(report, indent=1),
                                                   encoding="utf-8")
    print(f"\nwrote {OUT/'simulator_validation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
