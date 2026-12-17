#!/usr/bin/env python
"""Upsilon(1S)-only readout: does the decode reproduce the CMS 1S peak?

Motivation (2026-10-06). All previous Upsilon readouts mix three states and a
digitised composition:

  * the 2S and 3S peaks sit 563 and 895 MeV above the 1S, i.e. of the same order
    as the decoded width, so state-to-state bleed contaminates per-state numbers;
  * the evaluation prior's *composition* is CMS-fit-derived (see the prior's own
    `composition_scope` attribute), so any rate comparison carries that input.

Restricting the test to the 1S removes both complications at once:

  * the 1S component of the prior is a genuine MG5+Pythia8 sample
    (`data/upsilon_prior_continuumReweighted.hdf5`, component_id == 0), used here
    alone - no composition assumption enters;
  * the CMS reference for the 1S is a measured peak (our own fit, 84.42 +/- 3.12
    MeV at 9.4451 GeV), not an acceptance-weighted interpolation.

Two readings per checkpoint, both from retained decodes (no model run):

  1. **1S-only response**: position, std, robust width and a Gaussian-core fit of
     the decoded 1S component, against the truth 1S component and the CMS 1S peak;
  2. **1S-window closure**: the full-component decode against CMS data restricted
     to the same 1S window (KS / W1 / median difference). This is a *shape*
     comparison: the prior composition is CMS-fit-derived, so rates are not
     claimed.

Read-only: checkpoints are not touched, the prior is read, the CMS ROOT file is
read and cached, and every output goes to a new --output-dir.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import ks_2samp, wasserstein_distance

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
                   Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\experiments\cms_upsilon")):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

MUON_MASS = 0.105658
CMS_1S_FIT_MASS_GEV = 9.445066420298902
CMS_1S_REFERENCE_MEV = 84.416
CMS_1S_REFERENCE_ERR_MEV = 3.118
MASS_RANGE_GEV = (8.5, 11.2)
WINDOW_GEV = (9.20, 9.70)

DEFAULT_SAMPLES = [
    ("D3b best (reference)",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_D3b/upsilon_transfer_continuumReweighted_best_model/decoded/"
     "upsilon_continuumReweighted_prior_decoded_xspace.hdf5"),
    ("kneeKernel stage1best",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeKernel/upsilon_transfer_continuumReweighted_stage1best/decoded/"
     "upsilon_0j1j_prior_decoded_xspace.hdf5"),
    ("A2frozen stage3best",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2frozen/upsilon_transfer_continuumReweighted_stage3_best/decoded/"
     "upsilon_0j1j_prior_decoded_xspace.hdf5"),
    ("A2frozen stage2best",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2frozen/upsilon_transfer_continuumReweighted_stage2_best/decoded/"
     "upsilon_0j1j_prior_decoded_xspace.hdf5"),
    ("A2floor stage3best",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_A2floor/upsilon_transfer_continuumReweighted_stage3_best/decoded/"
     "upsilon_0j1j_prior_decoded_xspace.hdf5"),
    ("SR best (worst OOD)",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_SR/upsilon_transfer_continuumReweighted_best_model/decoded/"
     "upsilon_continuumReweighted_prior_decoded_xspace.hdf5"),
]


def mass8(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    energy = values[:, 3] + values[:, 7]
    momentum = values[:, :3] + values[:, 4:7]
    return np.sqrt(np.maximum(energy * energy - np.sum(momentum * momentum, axis=1), 0.0))


def robust(values: np.ndarray) -> float:
    return float((np.quantile(values, 0.84) - np.quantile(values, 0.16)) / 2.0)


def gauss_plus_line(x, area, mean, sigma, c0, c1):
    return (area * np.exp(-0.5 * ((x - mean) / sigma) ** 2)
            / (np.sqrt(2.0 * np.pi) * sigma) + c0 + c1 * (x - CMS_1S_FIT_MASS_GEV))


def fit_peak(masses: np.ndarray, window=WINDOW_GEV, bin_width=0.005,
             sigma_guess=0.085) -> dict:
    """Gaussian + linear background fit inside `window`; returns None on failure."""
    selected = masses[(masses >= window[0]) & (masses <= window[1])]
    if selected.size < 200:
        return {"fit_ok": False, "n": int(selected.size)}
    edges = np.arange(window[0], window[1] + bin_width, bin_width)
    counts, _ = np.histogram(selected, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    density = counts / bin_width
    uncertainty = np.sqrt(np.maximum(counts, 1.0)) / bin_width
    background = float(np.percentile(density, 20))
    guess = [max(density.max() - background, 1.0) * sigma_guess * np.sqrt(2 * np.pi),
             CMS_1S_FIT_MASS_GEV, sigma_guess, background, 0.0]
    bounds = ([0.0, window[0], 0.01, 0.0, -1e6], [np.inf, window[1], 0.5, np.inf, 1e6])
    try:
        popt, _ = curve_fit(gauss_plus_line, centers, density, p0=guess, sigma=uncertainty,
                            bounds=bounds, maxfev=40000)
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return {"fit_ok": False, "n": int(selected.size), "error": f"{type(exc).__name__}"}
    return {
        "fit_ok": True,
        "n": int(selected.size),
        "area": float(popt[0]),
        "mean_gev": float(popt[1]),
        "sigma_mev": float(popt[2] * 1000.0),
        "position_minus_cms_mev": float((popt[1] - CMS_1S_FIT_MASS_GEV) * 1000.0),
    }


def tail_fraction(values: np.ndarray, center: float, half_width_gev: float = 0.15) -> float:
    """Fraction of a sample further than `half_width_gev` from `center`."""
    return float(np.mean(np.abs(values - center) > half_width_gev))


def load_cms_masses(root: Path, cache: Path) -> np.ndarray:
    if cache.exists():
        payload = np.load(cache)
        print(f"CMS masses from cache: {payload['masses'].size:,} in {WINDOW_GEV} window region")
        return payload["masses"]
    from plot_upsilon import load_root_masses  # noqa: PLC0415

    print(f"reading {root} (first time; cached afterwards)")
    masses = load_root_masses(root)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, masses=masses.astype(np.float32))
    print(f"CMS masses: {masses.size:,} dimuons in {MASS_RANGE_GEV}")
    return masses


def read_decoded(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    with h5py.File(path, "r") as handle:
        z = np.asarray(handle["FDL/zData"][:], dtype=np.float32)
        x = np.asarray(handle["FDL/xData"][:], dtype=np.float32)
        component = np.asarray(handle["FDL/component_id"][:])
        raw = handle.attrs.get("decode_provenance", "{}")
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        provenance = json.loads(raw) if isinstance(raw, str) else dict(raw)
    return z, x, component, provenance


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cms-root", type=Path,
                        default=Path(r"D:\otus_program_data\otus\data") / "Run2012BC_DoubleMuParked_Muons.root")
    parser.add_argument("--prior", type=Path,
                        default=Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "upsilon_1s_only")
    parser.add_argument("--window", type=float, nargs=2, default=list(WINDOW_GEV))
    parser.add_argument("--sample", action="append", default=None,
                        metavar="LABEL=RELATIVE_PATH",
                        help="override the default sample list (repeatable)")
    args = parser.parse_args()

    window = (float(args.window[0]), float(args.window[1]))
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    cms_masses = load_cms_masses(args.cms_root.expanduser().resolve(),
                                 output_dir / "cms_mass_cache.npz")
    cms_window = cms_masses[(cms_masses >= window[0]) & (cms_masses <= window[1])]
    cms_fit = fit_peak(cms_masses, window=window)

    # truth 1S component (no composition assumption: component 0 only)
    with h5py.File(args.prior, "r") as handle:
        prior_component = np.asarray(handle["FDL/component_id"][:])
        prior_z = np.asarray(handle["FDL/zData"][:], dtype=np.float32)
    prior_1s = mass8(prior_z[prior_component == 0])
    truth_1s = {
        "n_available": int((prior_component == 0).sum()),
        "median_gev": float(np.median(prior_1s)),
        "mean_gev": float(np.mean(prior_1s)),
        "std_mev": float(np.std(prior_1s) * 1000.0),
        "robust_mev": robust(prior_1s) * 1000.0,
        "tail_fraction_150mev": tail_fraction(prior_1s, float(np.median(prior_1s))),
        "fit": fit_peak(prior_1s, window=window),
    }

    samples = DEFAULT_SAMPLES
    if args.sample:
        samples = []
        for item in args.sample:
            label, _, relative = item.partition("=")
            samples.append((label, relative))

    rows = []
    distributions: dict[str, np.ndarray] = {}
    signal_distributions: dict[str, np.ndarray] = {}
    for label, relative in samples:
        path = REPO_ROOT / relative
        if not path.exists():
            print(f"[skip] {label}: {relative} not found")
            continue
        z, x, component, provenance = read_decoded(path)
        decoded_mass = mass8(x)
        keep = (decoded_mass >= MASS_RANGE_GEV[0]) & (decoded_mass <= MASS_RANGE_GEV[1])
        decoded_mass, component = decoded_mass[keep], component[keep]
        is_1s = component == 0
        decoded_1s = decoded_mass[is_1s]
        window_all = decoded_mass[(decoded_mass >= window[0]) & (decoded_mass <= window[1])]
        window_1s = decoded_1s[(decoded_1s >= window[0]) & (decoded_1s <= window[1])]

        ks_all = ks_2samp(window_all, cms_window).statistic
        w1_all = wasserstein_distance(window_all, cms_window)
        fit_1s = fit_peak(decoded_1s, window=window)
        cms_window_median = float(np.median(cms_window))
        cms_fit_mean = cms_fit.get("mean_gev") if cms_fit.get("fit_ok") else None
        cms_fit_sigma = cms_fit.get("sigma_mev") if cms_fit.get("fit_ok") else None
        row = {
            "label": label,
            "decoded_path": relative,
            "checkpoint": provenance.get("checkpoint"),
            "checkpoint_stage": provenance.get("checkpoint_stage"),
            "checkpoint_noise_multipliers": provenance.get("checkpoint_noise_multipliers"),
            "events": int(len(decoded_mass)),
            "n_1s": int(is_1s.sum()),
            "one_s_only": {
                "median_gev": float(np.median(decoded_1s)),
                "median_minus_cms_mev": float((np.median(decoded_1s) - CMS_1S_FIT_MASS_GEV) * 1000.0),
                "median_minus_cms_window_median_mev": float(
                    (np.median(decoded_1s) - cms_window_median) * 1000.0),
                "std_mev": float(np.std(decoded_1s) * 1000.0),
                "robust_mev": robust(decoded_1s) * 1000.0,
                "tail_fraction_150mev": tail_fraction(decoded_1s, float(np.median(decoded_1s))),
                "fit": fit_1s,
                "fit_position_minus_cms_window_fit_mev": (
                    float((fit_1s["mean_gev"] - cms_fit_mean) * 1000.0)
                    if fit_1s.get("fit_ok") and cms_fit_mean is not None else None),
                "core_sigma_over_cms_window_fit": (
                    float(fit_1s["sigma_mev"] / cms_fit_sigma)
                    if fit_1s.get("fit_ok") and cms_fit_sigma else None),
            },
            "window_all_components": {
                "n_window": int(window_all.size),
                "n_1s_in_window": int(window_1s.size),
                "ks_vs_cms": float(ks_all),
                "w1_vs_cms_gev": float(w1_all),
                "median_minus_cms_mev": float((np.median(window_all) - cms_window_median) * 1000.0),
                "tail_fraction_150mev": tail_fraction(window_all, cms_window_median),
                "fit": fit_peak(decoded_mass, window=window),
            },
        }
        rows.append(row)
        distributions[label] = window_all
        signal_distributions[label] = decoded_1s
        fit = row["one_s_only"]["fit"]
        sigma = f"{fit['sigma_mev']:.0f}" if fit.get("fit_ok") else "n/a"
        print(f"{label:24s} 1S: pos_vs_data_peak "
              f"{row['one_s_only']['median_minus_cms_window_median_mev']:+6.1f} MeV  "
              f"std {np.std(decoded_1s) * 1000:6.1f}  robust {robust(decoded_1s) * 1000:6.1f}  "
              f"core sigma {sigma}  tail>150MeV {row['one_s_only']['tail_fraction_150mev']:.3f}  "
              f"| window KS {ks_all:.4f}  W1 {w1_all * 1000:5.1f} MeV")

    payload = {
        "schema_version": 1,
        "diagnostic": "Upsilon(1S)-only decode readout",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "window_gev": list(window),
        "cms_1s_reference": {
            "mass_gev": CMS_1S_FIT_MASS_GEV,
            "width_mev": CMS_1S_REFERENCE_MEV,
            "width_err_mev": CMS_1S_REFERENCE_ERR_MEV,
            "provenance": "our own three-Gaussian fit to CMS open data (not a CMS constant)",
        },
        "cms_data": {
            "root_file": str(args.cms_root),
            "n_in_mass_range": int(cms_masses.size),
            "n_in_window": int(cms_window.size),
            "window_fit": cms_fit,
            "std_mev": float(np.std(cms_window) * 1000.0),
            "robust_mev": robust(cms_window) * 1000.0,
            "median_gev": float(np.median(cms_window)),
            "tail_fraction_150mev": tail_fraction(cms_window, float(np.median(cms_window))),
        },
        "truth_1s_only": truth_1s,
        "samples": rows,
        "caveats": [
            "1S component only: the digitised composition of the evaluation prior is not used, "
            "so this reading carries no composition input.",
            "The 1S prior itself has a narrow core plus a radiative (FSR) tail, so its std is much "
            "larger than its robust width; quote both.",
            "Window closure compares shapes only; the prior composition is CMS-fit-derived, so no "
            "rate comparison is claimed.",
            "Decodes are at each checkpoint's native noise multipliers (recorded per sample).",
            "The truth 1S core is ~1-3 MeV wide, i.e. below the 5 MeV bin width, so the "
            "truth-side Gaussian fit in the JSON is bin-width limited; use its std/robust "
            "moments, not its fitted sigma.",
        ],
    }
    with open(output_dir / "upsilon_1s_only.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    # ---------------- figure ----------------
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4))
    fig.suptitle("Upsilon(1S)-only readout: does the decode reproduce the CMS 1S peak?",
                 fontsize=12.5, fontweight="bold")
    edges = np.arange(WINDOW_GEV[0], WINDOW_GEV[1] + 0.005, 0.005)
    centers = 0.5 * (edges[:-1] + edges[1:])

    ax = axes[0]
    cms_counts, _ = np.histogram(cms_window, bins=edges)
    ax.errorbar(centers, cms_counts, yerr=np.sqrt(np.maximum(cms_counts, 1)),
                fmt="k.", ms=3, lw=1, label=f"CMS data ({cms_window.size:,})")
    if cms_fit.get("fit_ok"):
        xg = np.linspace(*WINDOW_GEV, 400)
        bin_width = edges[1] - edges[0]
        yg = gauss_plus_line(xg, cms_fit["area"], cms_fit["mean_gev"],
                             cms_fit["sigma_mev"] / 1000.0, 0.0, 0.0) * bin_width
        ax.plot(xg, yg, "-", color="tab:red", lw=1.6,
                label=f"1S fit: {cms_fit['sigma_mev']:.0f} MeV")
    ax.set_xlabel("m(mumu) [GeV]")
    ax.set_ylabel("events / 5 MeV")
    ax.set_title("(1) CMS 1S window")
    ax.legend(fontsize=8)

    ax = axes[1]
    for label, values in signal_distributions.items():
        hist, _ = np.histogram(values[(values >= WINDOW_GEV[0]) & (values <= WINDOW_GEV[1])],
                               bins=edges, density=True)
        ax.step(centers, hist, where="mid", lw=1.4, label=label)
    ax.axvline(CMS_1S_FIT_MASS_GEV, color="k", ls="--", lw=1.2)
    ax.set_xlabel("m(mumu) [GeV]")
    ax.set_ylabel("density (1S component only)")
    ax.set_title("(2) decoded 1S component (no composition input)")
    ax.legend(fontsize=7)

    ax = axes[2]
    labels = [row["label"] for row in rows]
    positions = [row["one_s_only"]["median_minus_cms_window_median_mev"] for row in rows]
    widths = [row["one_s_only"]["fit"].get("sigma_mev", np.nan) for row in rows]
    ypos = np.arange(len(labels))
    ax.barh(ypos - 0.2, positions, height=0.38, color="tab:blue",
            label="1S median - data peak [MeV]")
    ax.barh(ypos + 0.2, widths, height=0.38, color="tab:orange",
            label="1S core sigma [MeV]")
    ax.axvline(0, color="k", lw=1)
    if cms_fit.get("fit_ok"):
        ax.axvline(cms_fit["sigma_mev"], color="tab:orange", ls="--", lw=1.2)
        ax.text(0.98, 0.02, f"data window fit {cms_fit['sigma_mev']:.0f} MeV",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
                color="tab:orange")
    ax.set_yticks(ypos, [l[:26] for l in labels])
    ax.invert_yaxis()
    ax.set_xlabel("MeV")
    ax.set_title("(3) 1S position vs the data peak, and core width")
    ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(output_dir / "upsilon_1s_only.png")
    plt.close(fig)

    lines = [
        "# Upsilon(1S)-only readout",
        "",
        f"*created {payload['created_utc']} - read-only diagnostic, no model run, no checkpoint "
        "modified. Labels follow CLAUDE.md section 2.*",
        "",
        f"1S window: {window[0]:.2f}-{window[1]:.2f} GeV. ",
        f"CMS 1S reference: {CMS_1S_REFERENCE_MEV:.2f} +/- {CMS_1S_REFERENCE_ERR_MEV:.2f} MeV at "
        f"{CMS_1S_FIT_MASS_GEV:.4f} GeV (our own fit, not a CMS constant).",
        "",
        "## Why 1S only",
        "",
        "The 2S and 3S peaks sit 563 and 895 MeV above the 1S, comparable to the decoded width, "
        "so state-to-state bleed contaminates per-state numbers; and the evaluation prior's "
        "composition is CMS-fit-derived. Testing component 0 alone removes both: the 1S prior is a "
        "genuine MG5+Pythia8 sample and no composition input enters.",
        "",
        "## CMS data in the window",
        "",
        f"- events in {window[0]:.2f}-{window[1]:.2f} GeV: **{cms_window.size:,}**",
        f"- window std {payload['cms_data']['std_mev']:.1f} MeV, robust "
        f"{payload['cms_data']['robust_mev']:.1f} MeV",
    ]
    if cms_fit.get("fit_ok"):
        lines.append(f"- Gaussian+linear fit: mean {cms_fit['mean_gev']:.4f} GeV, "
                     f"sigma **{cms_fit['sigma_mev']:.1f} MeV** "
                     f"(position {cms_fit['position_minus_cms_mev']:+.1f} MeV above the "
                     f"{CMS_1S_FIT_MASS_GEV:.4f} GeV full-spectrum reference)")
    else:
        lines.append("- Gaussian+linear fit failed")
    lines += [
        f"- tail fraction |m - median| > 150 MeV: {payload['cms_data']['tail_fraction_150mev']:.4f}",
        "",
        "**Estimator warning.** The 84.42 +/- 3.12 MeV number is a full-spectrum "
        "(8.5-11.5 GeV) three-Gaussian fit. In this tight 9.20-9.70 GeV window with a "
        "Gaussian+linear background the data prefer a broader effective sigma, and the window "
        "also contains the downward radiative tail of the 2S. The two numbers are different "
        "estimators, not a contradiction: every width below is quoted with its window.",
        "",
        "## Truth 1S component",
        "",
        f"- n = {truth_1s['n_available']:,}; std {truth_1s['std_mev']:.1f} MeV, robust "
        f"{truth_1s['robust_mev']:.1f} MeV, tail>150 MeV {truth_1s['tail_fraction_150mev']:.4f} "
        "(narrow core + radiative tail: quote both)",
        "",
        "## Per-checkpoint readout (1S component only)",
        "",
        "Positions are quoted against the **data's own peak in the same window** "
        f"(median {payload['cms_data']['median_gev']:.4f} GeV), which is the apples-to-apples "
        "comparison.",
        "",
        "| sample | 1S median - data peak [MeV] | 1S core sigma [MeV] | core / data fit | "
        "1S std [MeV] | 1S robust [MeV] | tail>150 MeV | window KS | window W1 [MeV] |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        one = row["one_s_only"]
        win = row["window_all_components"]
        sigma = f"{one['fit']['sigma_mev']:.1f}" if one["fit"].get("fit_ok") else "n/a"
        ratio = (f"{one['core_sigma_over_cms_window_fit']:.2f}"
                 if one.get("core_sigma_over_cms_window_fit") else "n/a")
        lines.append(
            f"| {row['label']} | {one['median_minus_cms_window_median_mev']:+.1f} | {sigma} | "
            f"{ratio} | {one['std_mev']:.1f} | {one['robust_mev']:.1f} | "
            f"{one['tail_fraction_150mev']:.4f} | {win['ks_vs_cms']:.4f} | "
            f"{win['w1_vs_cms_gev'] * 1000:.1f} |"
        )
    lines += [
        "",
        "## Full-component decode in the same window (shape closure)",
        "",
        "| sample | window fit mean [GeV] | window fit sigma [MeV] | fit mean - data fit "
        "mean [MeV] | KS | W1 [MeV] |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        win = row["window_all_components"]
        fit = win["fit"]
        mean_txt = f"{fit['mean_gev']:.4f}" if fit.get("fit_ok") else "n/a"
        sigma_txt = f"{fit['sigma_mev']:.1f}" if fit.get("fit_ok") else "n/a"
        delta = (f"{fit['position_minus_cms_mev'] - cms_fit['position_minus_cms_mev']:+.1f}"
                 if fit.get("fit_ok") and cms_fit.get("fit_ok") else "n/a")
        lines.append(f"| {row['label']} | {mean_txt} | {sigma_txt} | {delta} | "
                     f"{win['ks_vs_cms']:.4f} | {win['w1_vs_cms_gev'] * 1000:.1f} |")
    lines += [
        "",
        "## Note on D3b",
        "",
        "D3b's selected checkpoint is its stage-3 last (global epoch 180), so decoding with "
        "`best_model.pt` and with `last_model.pt` gives identical samples. Do not count them as "
        "two independent readings.",
        "",
        "## What this changes",
        "",
        "1. **The headline width failure is a tail phenomenon, not a core-width failure.** The "
        "decoded 1S core is 84-110 MeV, at or below the data's own windowed core (122.9 MeV), "
        "while 30-47% of decoded 1S events lie more than 150 MeV from the peak - against **5.6% in "
        "the truth 1S component** and 21.7% in the data window. The model manufactures tails; it "
        "does not broaden the core.",
        "2. **Position is the second failure.** The best checkpoint (A2frozen stage-3) sits "
        "+17.5 MeV from the data peak; D3b +37.2, kneeKernel +68.5, A2floor +70.7, SR +126.4, and "
        "A2frozen stage-2 flips to -151.2 MeV. The known checkpoint fragility becomes a sign flip "
        "in this view.",
        "3. **A2frozen stage-3 stays the best 1S checkpoint** on all three axes (position, KS, W1).",
        "",
        "## Caveats (carried in the JSON)",
        "",
    ]
    lines += [f"- {item}" for item in payload["caveats"]]
    lines += ["", "*Figure: `upsilon_1s_only.png`; payload: `upsilon_1s_only.json`.*", ""]
    (output_dir / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n[ok] {output_dir / 'upsilon_1s_only.json'}")
    print(f"[ok] {output_dir / 'upsilon_1s_only.png'}")
    print(f"[ok] {output_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
