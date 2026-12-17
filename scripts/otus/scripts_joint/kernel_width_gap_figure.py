#!/usr/bin/env python
"""Where the ~6 % width gap lives: one figure for the kernel amplitude question.

The claim this figure has to support: after the mean map is taken out of the way,
the response's predicted Y(1S) resolution is ~0.9x the CMS fitted resolution, and
the gap is a property of the NOISE KERNEL, not of the mean map and not of the
prior.

Three panels, all from the same decodes, all read-only:

1. **the kernel's direct signature.** The per-muon conditional scatter
   `std[log(pT_reco/pT_truth)]` at fixed truth. This is the quantity the kernel
   sets and the quantity the mean map used to contaminate; show it for a
   no-mean-map arm and for the free-MLP arm, against the Delphes reference.
2. **the same gap in the observable that is comparable to CMS.** The decoded
   1S component (a delta function to 4 %, so its width IS the response) fitted
   with the estimator the project uses on CMS, next to CMS with its own fit.
3. **the ratio, per arm and per prior**, with the CMS fitted sigma as the unit.

Run::

    python scripts_joint/kernel_width_gap_figure.py --device cuda
"""

from __future__ import annotations

import argparse
import importlib.util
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

ARMS = {
    "no map (MEANOFF)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdMEANOFF"
    / "best_model.pt",
    "learned-3 (LEARNED3)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdLEARNED3"
    / "best_model.pt",
    "free MLP (kneeStd)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt",
}
PRIORS = {
    "ckkwl_independent": Path(r"D:\otus_program_data\otus\data")
    / "cms_upsilon_mumu_mg5py8_ckkwl_8tev_inclusive_0j1j_fiducial_8p5_11p5_1M.hdf5",
    "continuumReweighted": Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5",
}
PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
CMS_CSV = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\experiments\cms_upsilon") / "data" / "Ymumu.csv"
WINDOW = (9.25, 9.68)
CMS_SIGMA = 0.084416      # our own fit, cms_upsilon_fit_results.csv
CMS_SIGMA_ERR = 0.003118
CMS_MU = 9.445066
COLORS = {"no map (MEANOFF)": "tab:green", "learned-3 (LEARNED3)": "tab:purple",
          "free MLP (kneeStd)": "tab:red", "Delphes reference": "black",
          "CMS data": "black"}


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


def log_ratio(pair, truth):
    return np.log(np.hypot(pair[..., 0], pair[..., 1]) / np.hypot(truth[..., 0], truth[..., 1]))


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


def load_cms() -> np.ndarray:
    spec = importlib.util.spec_from_file_location(
        "plot_upsilon_loader", Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\experiments\cms_upsilon") / "plot_upsilon.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    masses = module.load_csv_masses(CMS_CSV)
    return masses[np.isfinite(masses)]


def fit_gaussian_plus_line(counts: np.ndarray, edges: np.ndarray) -> dict:
    """Same estimator as the project's CMS fit, restricted to the 1S region."""
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    x, y = centres[keep], counts[keep].astype(np.float64)
    sigma_poisson = np.sqrt(np.maximum(y, 1.0))

    def solve(mu, sigma):
        basis = np.stack([np.exp(-0.5 * ((x - mu) / sigma) ** 2), np.ones_like(x), x - 9.45], axis=1)
        weight = 1.0 / sigma_poisson
        design = basis * weight[:, None]
        coefficients, *_ = np.linalg.lstsq(design, y * weight, rcond=None)
        chi2 = float(np.sum((design @ coefficients - y * weight) ** 2))
        return chi2, coefficients

    best = None
    for mu in np.linspace(9.35, 9.55, 41):
        for sigma in np.linspace(0.045, 0.150, 43):
            chi2, coefficients = solve(mu, sigma)
            if best is None or chi2 < best[0]:
                best = (chi2, mu, sigma, coefficients)
    chi2, mu, sigma, coefficients = best
    for mu2 in np.linspace(mu - 0.005, mu + 0.005, 11):
        for s2 in np.linspace(max(sigma - 0.005, 0.02), sigma + 0.005, 11):
            value, coefficients2 = solve(mu2, s2)
            if value < chi2:
                chi2, mu, sigma, coefficients = value, mu2, s2, coefficients2
    amplitude, c0, c1 = coefficients
    return {"mu": float(mu), "sigma": float(sigma), "amplitude": float(amplitude),
            "c0": float(c0), "c1": float(c1), "chi2_per_dof": chi2 / max(len(x) - 5, 1)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=0)
    parser.add_argument("--bin-mev", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "kernel_width_gap")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "cms_fitted_sigma_gev": CMS_SIGMA,
                    "cms_fitted_sigma_err_gev": CMS_SIGMA_ERR,
                    "cms_fitted_mu_gev": CMS_MU, "window_gev": list(WINDOW)}

    # ---- panel 1 data: the kernel's direct signature on the paired bench
    print("== paired bench per-muon scatter")
    with h5py.File(PAIRS, "r") as handle:
        keep = np.flatnonzero(handle["jpsi/match_status"][:] == 0)
        truth = handle["jpsi/truth"][:][keep].astype(np.float64)
        reco = handle["jpsi/reco"][:][keep].astype(np.float64)
    reference_scatter = log_ratio(reco, truth).ravel()
    print(f"   Delphes reference std {np.std(reference_scatter):.5f}")
    per_muon: dict = {"Delphes reference": reference_scatter}
    models = {}
    for name, path in ARMS.items():
        if not path.exists():
            print(f"   missing {name}")
            continue
        model, checkpoint, _config = load_frozen_model(path, device)
        model.set_noise_multipliers(1.0, 0.25)
        models[name] = model
        decoded = decode(model, truth, device)
        per_muon[name] = log_ratio(decoded, truth).ravel()
        print(f"   {name:22s} std {np.std(per_muon[name]):.5f} "
              f"({np.std(per_muon[name])/np.std(reference_scatter):.3f}x reference)")
    report["per_muon_scatter"] = {k: float(np.std(v)) for k, v in per_muon.items()}

    # ---- panels 2-3 data: the 1S peak, matched estimator
    cms = load_cms()
    cms = cms[(cms > 8.5) & (cms < 11.5)]
    edges = np.arange(9.00, 9.9001, args.bin_mev / 1000.0)
    cms_counts, _ = np.histogram(cms, bins=edges)
    cms_fit = fit_gaussian_plus_line(cms_counts, edges)
    print(f"== CMS: {len(cms)} events, refit sigma {cms_fit['sigma']*1000:.2f} MeV "
          f"(retained {CMS_SIGMA*1000:.2f})")
    report["cms_refit"] = cms_fit
    report["cms_refit_over_retained"] = cms_fit["sigma"] / CMS_SIGMA

    peak: dict = {}
    for prior_name, prior_path in PRIORS.items():
        if not prior_path.exists():
            continue
        with h5py.File(prior_path, "r") as handle:
            data = handle["FDL/zData"][:].astype(np.float64)
            component = handle["FDL/component_id"][:]
        if args.events:
            data, component = data[: args.events], component[: args.events]
        data = data.reshape(-1, 2, 4)
        is_1s = component == 0
        truth_mass = mass_of(data)
        print(f"== prior {prior_name}: {len(data)} events, {int(is_1s.sum())} in the 1S component "
              f"(truth robust width {np.subtract(*np.percentile(truth_mass[is_1s], [84, 16]))/2*1000:.2f} MeV)")
        peak[prior_name] = {}
        for name, model in models.items():
            decoded = decode(model, data, device)
            values = mass_of(decoded)[is_1s]
            counts, _ = np.histogram(values, bins=edges)
            fit = fit_gaussian_plus_line(counts, edges)
            peak[prior_name][name] = {"counts": counts.tolist(), "fit": fit,
                                      "ratio": fit["sigma"] / CMS_SIGMA}
            print(f"   {name:22s} 1S fit sigma {fit['sigma']*1000:7.2f} MeV "
                  f"= {fit['sigma']/CMS_SIGMA:.3f} x CMS")
    report["peaks"] = {p: {a: {"sigma": v["fit"]["sigma"], "ratio": v["ratio"],
                               "mu": v["fit"]["mu"]} for a, v in arms.items()}
                       for p, arms in peak.items()}
    report["edges"] = edges.tolist()
    report["cms_counts"] = cms_counts.tolist()

    (output_dir / "kernel_width_gap.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    make_figure(report, per_muon, peak, edges, cms_counts, cms_fit, output_dir)
    print(f"\nwrote {output_dir}")
    return 0


def make_figure(report, per_muon, peak, edges, cms_counts, cms_fit, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure = plt.figure(figsize=(17.5, 5.4))
    grid = figure.add_gridspec(1, 3, width_ratios=[1.0, 1.35, 0.85], wspace=0.28)

    # ---- panel 1: per-muon conditional scatter
    axis = figure.add_subplot(grid[0, 0])
    bins = np.linspace(-0.08, 0.08, 120)
    for name, values in per_muon.items():
        axis.hist(values, bins=bins, histtype="step", lw=1.6, density=True,
                  color=COLORS.get(name, "grey"), label=f"{name}  ({np.std(values):.4f})")
    axis.set_yscale("log")
    axis.set_xlabel(r"$\log(p_T^{reco}/p_T^{truth})$ per muon")
    axis.set_ylabel("density")
    axis.set_title("(1) the kernel's direct signature\npaired bench, native noise", fontsize=10)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=7)

    # ---- panel 2: the 1S peak, matched estimator
    axis = figure.add_subplot(grid[0, 1])
    centres = 0.5 * (edges[:-1] + edges[1:])
    axis.step(centres, cms_counts / cms_counts.max(), where="mid", color="black", lw=2.0,
              label=f"CMS data ({int(cms_counts.sum())} ev, fit {cms_fit['sigma']*1000:.1f} MeV)")
    for prior_name, arms in peak.items():
        for name, payload in arms.items():
            counts = np.asarray(payload["counts"], dtype=float)
            axis.step(centres, counts / counts.max(), where="mid", lw=1.3, alpha=0.9,
                      color=COLORS.get(name, "grey"),
                      ls="-" if prior_name.startswith("ckkwl") else "--",
                      label=f"{name} [{prior_name[:9]}]  {payload['ratio']:.3f}x")
    axis.axvspan(*WINDOW, color="tab:green", alpha=0.06)
    axis.axvline(CMS_MU, color="grey", ls=":", lw=1)
    axis.set_xlabel(r"$m_{\mu\mu}$ [GeV]")
    axis.set_ylabel("normalised to peak")
    axis.set_title("(2) the same gap in the CMS-comparable observable\n"
                   r"decoded 1S component ($\delta$-like) vs CMS, same fit form", fontsize=10)
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=6.5)

    # ---- panel 3: the ratio ladder
    axis = figure.add_subplot(grid[0, 2])
    labels, values, colors = [], [], []
    for prior_name, arms in peak.items():
        for name, payload in arms.items():
            labels.append(f"{name.split(' (')[0]}\n{prior_name[:9]}")
            values.append(payload["ratio"])
            colors.append(COLORS.get(name, "grey"))
    positions = np.arange(len(labels))
    axis.barh(positions, values, color=colors, alpha=0.9)
    axis.axvline(1.0, color="black", ls="--", lw=1.4, label="= CMS fitted sigma")
    band = CMS_SIGMA_ERR / CMS_SIGMA
    axis.axvspan(1 - band, 1 + band, color="grey", alpha=0.18,
                 label=f"CMS fit uncertainty (+-{band*100:.0f}%)")
    for position, value in zip(positions, values):
        axis.text(value + 0.012, position, f"{value:.3f}", va="center", fontsize=8)
    axis.set_yticks(positions)
    axis.set_yticklabels(labels, fontsize=7)
    axis.invert_yaxis()
    axis.set_xlim(0.80, 1.32)
    axis.set_xlabel(r"decoded 1S $\sigma$ / CMS fitted $\sigma$")
    axis.set_title("(3) where each arm lands", fontsize=10)
    axis.grid(alpha=0.25, axis="x")
    axis.legend(frameon=False, fontsize=7, loc="lower right")

    figure.savefig(output_dir / "fig_kernel_width_gap.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    print("figure: fig_kernel_width_gap.png")


if __name__ == "__main__":
    raise SystemExit(main())
