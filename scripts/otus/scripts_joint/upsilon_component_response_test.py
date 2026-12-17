#!/usr/bin/env python
"""Component-resolved forward-response test: signal and continuum separately.

The design (2026-10-13). The training prior carries per-event component labels
(`FDL/component_id`), and the response is applied per event, so the decoded
sample can be split back into its components. That gives a *matched-estimator*
comparison against CMS which no marginal observable can give:

* the **signal component** (id 0, the Y(1S)) has an intrinsic robust width of
  3.18 MeV, i.e. 3.8 % of the 84.4 MeV CMS resolution, so it is a delta function
  to better than 4 %. Whatever width the decoded signal peak shows is therefore
  the response's own resolution, and it is fitted with the same estimator used on
  CMS;
* the **continuum component** (id 3) is 991 MeV wide and is therefore nearly flat
  across the +/-1.5 sigma window; its density there is a pure normalisation check;
* **component mixing** is observable: if the response moves events between the
  components, the 1S purity inside the window changes even when every marginal is
  satisfied. That is the one measurement the marginal objective cannot fake, and
  the check is a two-sided one - purity must not go UP either.

Boundary stated up front. Training is unpaired, so the component label is the
*prior's* assumption, not information the model was given. The response is never
told which component an event belongs to. A component-remapping response that
leaves the marginals intact would pass this test's shape axes while getting the
assignment wrong; the purity index is the axis that catches it, but it is limited
by how well the prior's own purity is known. The comparison can therefore falsify
a response, not certify it.

Run::

    python scripts_joint/upsilon_component_response_test.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402

# The independent prior: MG5+Pythia8 CKKWL, NOT derived from a CMS fit, and it
# carries component labels. The continuum-reweighted file is also read for
# comparison, but its composition was derived from the CMS fit, so part of any
# agreement with CMS is built in by construction.
PRIORS = {
    "ckkwl_independent": Path(r"D:\otus_program_data\otus\data")
    / "cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5",
    "continuumReweighted": Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5",
}
ARMS = {
    "free MLP (kneeStd)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt",
    "no map (MEANOFF)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdMEANOFF"
    / "best_model.pt",
    "structured (STRUCT2)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdSTRUCT2"
    / "best_model.pt",
    "learned-3 (LEARNED3)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdLEARNED3"
    / "best_model.pt",
    "kernel refit (kneeShape)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeShape"
    / "best_model.pt",
    "kernel +10% (kneeAmp)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeAmp"
    / "best_model.pt",
    "kernel trainable (AmpTrain)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeAmpTrain"
    / "best_model.pt",
    "anchor w=1 (Anchor)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeAmpAnchor"
    / "best_model.pt",
    "anchor w=20 (AnchorStrong)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeAmpAnchorStrong"
    / "best_model.pt",
    "anchor RMS (AnchorRMS)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeAmpAnchorRMS"
    / "best_model.pt",
    "discriminator (GAN)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeAmpGAN"
    / "best_model.pt",
    "encoder cycle (Cycle)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeAmpCycle"
    / "best_model.pt",
    # The mean-map pair and the structured mean at a trainable amplitude, read at
    # each arm's STAGE-1 best checkpoint. The stage-1 checkpoint is the project's
    # documented primary rule (postrun_plots.ps1: "every arm should be scored on
    # the SAME rule; the programme's primary rule is the stage-1 best"), and it
    # matters here because `best_model.pt` for these three 180-epoch arms is
    # selected across all stages and lands at a different epoch for each one -
    # 150, 160 and 60 respectively - which is not a controlled comparison.
    "Struct180 (structured mean, trainable)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint"
    / "Run_H_kneeAmpStruct180" / "best_RunHkneeAmpStruct180_stage1_deterministic_warmup.pt",
    "MeanOn (FREE mean, trainable)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint"
    / "Run_H_kneeAmpMeanOn" / "best_RunHkneeAmpMeanOn_stage1_deterministic_warmup.pt",
    "Std180 (absent mean, trainable)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint"
    / "Run_H_kneeAmpStd180" / "best_RunHkneeAmpStd180_stage1_deterministic_warmup.pt",
}
CMS_CSV = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\experiments\cms_upsilon") / "data" / "Ymumu.csv"
MUON_MASS = 0.1056583755
WINDOW = (9.25, 9.68)                 # +/-1.5 sigma around the CMS 1S fit
SIDEBANDS = ((8.55, 9.20), (9.72, 10.9))
# our own CMS fit, experiments/cms_upsilon/figures/cms_upsilon_fit_results.csv
CMS_FIT = {
    "1S": {"mass": 9.445066, "mass_err": 0.002976, "sigma": 0.084416, "sigma_err": 0.003118},
    "2S": {"mass": 10.016274, "sigma": 0.084335, "yield": 603.3},
    "3S": {"mass": 10.341689, "sigma": 0.080288, "yield": 412.4},
    "1S_yield": 2074.8,
}


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


def robust_half_width(values: np.ndarray) -> float:
    q16, q84 = np.percentile(values, [16, 84])
    return float((q84 - q16) / 2.0)


def fit_gaussian_plus_line(counts: np.ndarray, edges: np.ndarray) -> dict:
    """Least-squares Gaussian + linear background on a histogram.

    The same functional form the project's own CMS fit uses for the 1S peak
    (`plot_upsilon.py`, 3 Gaussians + background); here only the 1S region is
    fitted, so a single Gaussian plus a line is the matched estimator.
    """
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    x, y = centres[keep], counts[keep].astype(np.float64)
    sigma_poisson = np.sqrt(np.maximum(y, 1.0))

    def model(params, xv):
        amplitude, mu, sigma, c0, c1 = params
        return amplitude * np.exp(-0.5 * ((xv - mu) / sigma) ** 2) + c0 + c1 * (xv - 9.45)

    def residuals(params):
        return (model(params, x) - y) / sigma_poisson

    # bounded least squares by simple coordinate descent (no scipy dependency):
    # grid-then-refine on (mu, sigma), with the linear background solved exactly
    best = None
    for mu in np.linspace(9.35, 9.55, 41):
        for sigma in np.linspace(0.045, 0.150, 43):
            basis = np.stack([np.exp(-0.5 * ((x - mu) / sigma) ** 2), np.ones_like(x), x - 9.45], axis=1)
            weight = 1.0 / sigma_poisson
            design = basis * weight[:, None]
            target = y * weight
            coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
            chi2 = float(np.sum((design @ coefficients - target) ** 2))
            if best is None or chi2 < best[0]:
                best = (chi2, mu, sigma, coefficients)
    chi2, mu, sigma, coefficients = best
    # one refinement pass around the best point
    for mu in np.linspace(mu - 0.005, mu + 0.005, 11):
        for s in np.linspace(sigma - 0.005, sigma + 0.005, 11):
            if s <= 0:
                continue
            basis = np.stack([np.exp(-0.5 * ((x - mu) / s) ** 2), np.ones_like(x), x - 9.45], axis=1)
            weight = 1.0 / sigma_poisson
            design = basis * weight[:, None]
            target = y * weight
            coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
            value = float(np.sum((design @ coefficients - target) ** 2))
            if value < chi2:
                chi2, mu, sigma, coefficients = value, mu, s, coefficients
    amplitude, c0, c1 = coefficients
    dof = max(len(x) - 5, 1)
    return {
        "amplitude": float(amplitude),
        "mu_gev": float(mu),
        "sigma_gev": float(sigma),
        "background_c0": float(c0),
        "background_c1": float(c1),
        "chi2": chi2,
        "chi2_per_dof": chi2 / dof,
        "n_bins_used": int(len(x)),
    }


def load_cms(path: Path) -> np.ndarray:
    """Dimuon mass from the project's own CMS spectrum.

    Delegates to the loader the project's own CMS fit uses
    (`experiments/cms_upsilon/plot_upsilon.py:load_csv_masses`), which selects the
    columns **by name** (``E1/px1/py1/pz1`` and ``E2/px2/py2/pz2``). Column-index
    guessing is wrong here: the CSV interleaves a particle-type letter with the
    four-momenta, and the numeric blocks are not contiguous.
    """
    import importlib.util

    module_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\experiments\cms_upsilon") / "plot_upsilon.py"
    spec = importlib.util.spec_from_file_location("plot_upsilon_loader", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    masses = module.load_csv_masses(path)
    return masses[np.isfinite(masses)]


def decode(model, values: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 8)
    out = np.empty((len(flat), 2, 4), dtype=np.float64)
    with torch.no_grad():
        for start in range(0, len(flat), batch):
            block = flat[start:start + batch]
            tensor = torch.as_tensor(np.ascontiguousarray(block), dtype=torch.float32,
                                     device=device)
            out[start:start + len(block)] = (
                model.decode(tensor).detach().cpu().numpy().reshape(len(block), 2, 4)
            )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=0, help="cap prior events (0 = all)")
    parser.add_argument("--bin-mev", type=float, default=20.0)
    parser.add_argument("--lower", type=float, default=9.00)
    parser.add_argument("--upper", type=float, default=9.90)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "upsilon_component_response")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    edges = np.arange(args.lower, args.upper + 1e-9, args.bin_mev / 1000.0)
    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "window_gev": list(WINDOW),
        "sidebands_gev": [list(b) for b in SIDEBANDS],
        "fit_range_gev": [args.lower, args.upper],
        "bin_mev": args.bin_mev,
        "cms_fit_reference": CMS_FIT,
        "estimator": "binned least squares, Gaussian + linear background, same form as "
                     "plot_upsilon.py's CMS fit restricted to the 1S region",
        "boundary": "training is unpaired: the component label is the prior's assumption, "
                    "never a model input, so this test can falsify a response but not certify it",
        "prior_reference": {},
        "arms": {},
    }
    curves: dict = {"edges": edges.tolist()}

    # ---- the CMS side, same estimator
    cms_mass = load_cms(CMS_CSV)
    cms_counts, _ = np.histogram(cms_mass, bins=edges)
    cms_fit = fit_gaussian_plus_line(cms_counts, edges)
    report["cms"] = {
        "n_events": int(len(cms_mass)),
        "mass_median_gev": float(np.median(cms_mass)),
        "fit": cms_fit,
    }
    print(f"CMS: {len(cms_mass)} events, our own fit sigma {CMS_FIT['1S']['sigma']*1000:.2f} MeV; "
          f"refit here on the same bins: mu {cms_fit['mu_gev']:.4f} GeV, "
          f"sigma {cms_fit['sigma_gev']*1000:.2f} MeV (chi2/dof {cms_fit['chi2_per_dof']:.2f})")
    curves["cms"] = cms_counts.tolist()

    models = {}
    for name, path in ARMS.items():
        if not path.exists():
            print(f"missing arm {name}")
            continue
        model, checkpoint, _config = load_frozen_model(path, device)
        model.set_noise_multipliers(1.0, 0.25)   # native
        models[name] = model
        report["arms"][name] = {"checkpoint": str(path),
                                "global_epoch": checkpoint.get("global_epoch")}
        print(f"loaded {name}: epoch {checkpoint.get('global_epoch')}")

    for prior_name, prior_path in PRIORS.items():
        if not prior_path.exists():
            print(f"missing prior {prior_name}: {prior_path}")
            continue
        with h5py.File(prior_path, "r") as handle:
            data = handle["FDL/zData"][:].astype(np.float64)
            component = handle["FDL/component_id"][:]
        if args.events:
            data, component = data[: args.events], component[: args.events]
        data = data.reshape(-1, 2, 4)
        truth_mass = mass_of(data)
        window = (truth_mass >= WINDOW[0]) & (truth_mass <= WINDOW[1])
        in_signal = component == 0
        truth_purity = float(np.mean(in_signal[window])) if window.any() else float("nan")
        print(f"\n== prior {prior_name}: {len(data)} events, window {int(window.sum())}, "
              f"truth 1S purity in window {truth_purity:.4f}")
        prior_block: dict = {
            "path": str(prior_path),
            "n_events": int(len(data)),
            "window_events": int(window.sum()),
            "truth_purity_in_window": truth_purity,
            "truth_1S_robust_width_mev": robust_half_width(truth_mass[in_signal]) * 1000.0,
            "composition_in_window": {
                int(c): int(((component == c) & window).sum()) for c in np.unique(component)
            },
        }
        for name, model in models.items():
            decoded = decode(model, data, device)
            decoded_mass = mass_of(decoded)
            component_block: dict = {}

            sig = decoded_mass[in_signal]
            cont = decoded_mass[component == 3]
            sig_counts, _ = np.histogram(sig, bins=edges)
            cont_counts, _ = np.histogram(cont, bins=edges)
            all_counts, _ = np.histogram(decoded_mass, bins=edges)

            fit_sig = fit_gaussian_plus_line(sig_counts, edges)
            fit_all = fit_gaussian_plus_line(all_counts, edges)

            # component mixing: how much of the decoded signal window is 1S-tagged
            decoded_window = (decoded_mass >= WINDOW[0]) & (decoded_mass <= WINDOW[1])
            purity = float(np.mean(in_signal[decoded_window])) if decoded_window.any() else float("nan")
            retention = float(np.mean(decoded_window[in_signal]))

            component_block = {
                "signal_component_fit": fit_sig,
                "signal_sigma_over_cms_mev": fit_sig["sigma_gev"] / CMS_FIT["1S"]["sigma"],
                "all_components_fit": fit_all,
                "decoded_signal_robust_width_mev": robust_half_width(sig) * 1000.0,
                "decoded_signal_median_gev": float(np.median(sig)),
                "signal_median_minus_cms_fit_mev": (float(np.median(sig)) - CMS_FIT["1S"]["mass"]) * 1000.0,
                "decoded_purity_in_window": purity,
                "purity_shift": purity - truth_purity,
                "signal_window_retention": retention,
                "continuum_density_in_window": float(
                    cont_counts[(edges[:-1] >= WINDOW[0]) & (edges[1:] <= WINDOW[1])].sum()
                ) / max(int((component == 3).sum()), 1),
                "cms_density_in_window": float(
                    cms_counts[(edges[:-1] >= WINDOW[0]) & (edges[1:] <= WINDOW[1])].sum()
                ) / max(len(cms_mass), 1),
            }
            # two-sided purity check: the response must not enrich OR deplete 1S
            component_block["purity_consistent_with_truth"] = bool(
                abs(component_block["purity_shift"]) <= 0.10 * truth_purity
            )
            report["arms"][name].setdefault("priors", {})[prior_name] = component_block
            curves.setdefault("decoded", {}).setdefault(prior_name, {})[name] = {
                "signal": sig_counts.tolist(),
                "continuum": cont_counts.tolist(),
            }
            print(f"   {name:22s} 1S fit sigma {fit_sig['sigma_gev']*1000:7.2f} MeV "
                  f"({component_block['signal_sigma_over_cms_mev']:.3f}x CMS)  "
                  f"median-CMSfit {component_block['signal_median_minus_cms_fit_mev']:+7.1f} MeV  "
                  f"purity {purity:.4f} (truth {truth_purity:.4f}, shift {component_block['purity_shift']:+.4f})  "
                  f"retention {retention:.4f}")
        report["prior_reference"][prior_name] = prior_block

    (output_dir / "component_response.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        make_figures(curves, report, output_dir)
    except Exception as error:  # pragma: no cover
        print(f"[warn] figure generation failed: {error}")
    write_report(output_dir / "REPORT.md", report)
    print(f"\nwrote {output_dir}")
    return 0


def make_figures(curves: dict, report: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = np.asarray(curves["edges"])
    centres = 0.5 * (edges[:-1] + edges[1:])
    priors = [p for p in report["prior_reference"]]
    arms = [a for a in report["arms"] if "priors" in report["arms"][a]]

    # figure 1: signal component alone, per prior
    figure, axes = plt.subplots(1, len(priors), figsize=(6.4 * len(priors), 4.8), squeeze=False)
    for axis, prior in zip(axes[0], priors):
        axis.step(centres, curves["cms"], where="mid", color="black", lw=1.6, label="CMS data")
        for name in arms:
            block = curves["decoded"].get(prior, {}).get(name)
            if not block:
                continue
            axis.step(centres, block["signal"], where="mid", lw=1.3,
                      label=f"decoded 1S only - {name}")
        axis.axvline(9.4451, color="grey", ls=":", lw=1)
        axis.axvspan(9.25, 9.68, color="tab:green", alpha=0.07)
        axis.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
        axis.set_ylabel("events / 20 MeV")
        axis.set_title(f"{prior}\nsignal component only", fontsize=9)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(output_dir / "fig1_signal_component.png", dpi=150)
    plt.close(figure)

    # figure 2: fitted sigma and purity
    figure, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    width = 0.26
    positions = np.arange(len(arms))
    for index, prior in enumerate(priors):
        sigmas, purities = [], []
        for name in arms:
            block = report["arms"][name]["priors"].get(prior, {})
            sigmas.append(block.get("signal_sigma_over_cms_mev", np.nan))
            purities.append(block.get("purity_shift", np.nan))
        axes[0].bar(positions + (index - 0.5) * width, sigmas, width, label=prior, alpha=0.9)
        axes[1].bar(positions + (index - 0.5) * width, purities, width, label=prior, alpha=0.9)
    axes[0].axhline(1.0, color="black", ls="--", lw=1.2, label="= CMS fitted sigma")
    axes[0].set_ylabel(r"decoded 1S $\sigma$ / CMS fitted $\sigma$")
    axes[0].set_title(r"the width the response predicts for a $\delta$-like signal")
    axes[1].axhline(0.0, color="black", lw=0.8)
    axes[1].set_ylabel("purity shift in window")
    axes[1].set_title("component mixing (must not enrich or deplete 1S)")
    for axis in axes:
        axis.set_xticks(positions)
        axis.set_xticklabels(arms, fontsize=7, rotation=12)
        axis.grid(alpha=0.25, axis="y")
        axis.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    figure.savefig(output_dir / "fig2_width_and_purity.png", dpi=150)
    plt.close(figure)
    print("figures: fig1_signal_component.png, fig2_width_and_purity.png")


def write_report(path: Path, report: dict) -> None:
    lines = [
        "# Component-resolved Upsilon response test",
        "",
        f"*{report['created_utc']} - read-only, device `{report['device']}`.*",
        "",
        f"Window {report['window_gev']} GeV (the CMS 1S +/-1.5 sigma band), sidebands "
        f"{report['sidebands_gev']}, fit range {report['fit_range_gev']} GeV, "
        f"{report['bin_mev']:.0f} MeV bins.",
        "",
        f"Estimator: {report['estimator']}.",
        "",
        f"**Boundary.** {report['boundary']}.",
        "",
        "## 0. CMS side (same estimator)",
        "",
        f"{report['cms']['n_events']} events; refit here: mu "
        f"{report['cms']['fit']['mu_gev']:.4f} GeV, sigma "
        f"{report['cms']['fit']['sigma_gev']*1000:.2f} MeV "
        f"(chi2/dof {report['cms']['fit']['chi2_per_dof']:.2f}); our retained full fit is "
        f"{CMS_FIT['1S']['mass']:.4f} +/- {CMS_FIT['1S']['mass_err']*1000:.1f} MeV and "
        f"{CMS_FIT['1S']['sigma']*1000:.2f} +/- {CMS_FIT['1S']['sigma_err']*1000:.2f} MeV.",
        "",
    ]
    for prior, block in report["prior_reference"].items():
        lines += [
            f"## Prior `{prior}`",
            "",
            f"{block['n_events']} events; {block['window_events']} in the window; truth 1S purity "
            f"in the window **{block['truth_purity_in_window']:.4f}**; truth 1S robust width "
            f"{block['truth_1S_robust_width_mev']:.2f} MeV (a delta function to better than 4 %).",
            "",
            "| arm | 1S fitted sigma | / CMS sigma | median - CMS fit | purity (shift) | 1S retention |",
            "|---|---|---|---|---|---|",
        ]
        for arm in report["arms"]:
            entry = report["arms"][arm].get("priors", {}).get(prior)
            if not entry:
                continue
            lines.append(
                f"| {arm} | {entry['signal_component_fit']['sigma_gev']*1000:.2f} MeV | "
                f"**{entry['signal_sigma_over_cms_mev']:.3f}** | "
                f"{entry['signal_median_minus_cms_fit_mev']:+.1f} MeV | "
                f"{entry['decoded_purity_in_window']:.4f} ({entry['purity_shift']:+.4f}) | "
                f"{entry['signal_window_retention']:.4f} |"
            )
        lines.append("")
    lines += [
        "## Read",
        "",
        "* **1S fitted sigma / CMS sigma** is the primary axis: the decoded signal component is a "
        "delta convolved with the response, fitted the same way the CMS peak was.",
        "* **purity shift** is the axis the marginal objective cannot control: if the response "
        "moves events between components, the 1S fraction inside the window changes even when "
        "every marginal is satisfied. Both signs are a failure.",
        "* The `ckkwl_independent` prior is the honest one: its composition is not derived from a "
        "CMS fit. The `continuumReweighted` prior was built from one, so part of its agreement "
        "with CMS is built in by construction.",
        "",
        "## Files",
        "",
        "* `component_response.json`, `fig1_signal_component.png`, `fig2_width_and_purity.png`",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
