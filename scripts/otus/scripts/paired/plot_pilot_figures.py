#!/usr/bin/env python
"""Figures for the P1a low-mass paired Delphes pilot.

Reads the paired package and the audit JSON, writes PNGs into
``pilot_delphes/figures/``:

1. ``fig1_response_vs_pt.png``   measured conditional response vs the card's declaration
2. ``fig2_z_distribution.png``   z-score distribution: pilot card vs misspecified card
3. ``fig3_control_matrix.png``   sigma(z) and corr(z1,z2) for every control
4. ``fig4_mass_residual.png``    normalised pair-mass residual for the three samples
5. ``fig5_replica_floor.png``    per-event fixed-truth width from 64 replicas

Nothing is trained and no existing artifact is modified.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from paired_pilot_audit import (  # noqa: E402
    EFFICIENCY_BINS,
    PT_BINS,
    card_r,
    kinematics,
    z_scores,
)

SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}
COLORS = {"jpsi": "tab:blue", "z": "tab:red", "upsilon1s": "tab:green"}
ETA_LABELS = [r"$|\eta| \leq 0.5$", r"$0.5 < |\eta| \leq 1.5$", r"$1.5 < |\eta| \leq 2.4$"]


def declared_s(stats: dict) -> np.ndarray:
    return np.sqrt(np.log1p(card_r(stats["pt_true"], stats["abs_eta"]) ** 2))


def fig_response(data, stats_by_sample, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    for low, high, _a, _b in EFFICIENCY_BINS:
        for sample in SAMPLES:
            stats = stats_by_sample[sample]
            pt_true, log_ratio, s = stats["pt_true"], stats["log_ratio"], stats["s"]
            xs, ys, es, pred = [], [], [], []
            for pt_low, pt_high in PT_BINS:
                mask = (
                    (stats["abs_eta"] >= low) & (stats["abs_eta"] < high)
                    & (pt_true >= pt_low) & (pt_true < pt_high)
                )
                if mask.sum() < 100:
                    continue
                sigma = float(np.std(log_ratio[mask], ddof=1))
                xs.append(0.5 * (pt_low + min(pt_high, 60.0)))
                ys.append(sigma)
                es.append(sigma / math.sqrt(2 * (mask.sum() - 1)))
                pred.append(float(np.sqrt(np.mean(s[mask] ** 2))))
            if not xs:
                continue
            axes[0].errorbar(
                xs, ys, yerr=es, marker="o", ms=4, lw=1.0, ls="--", capsize=2,
                color=COLORS[sample], alpha=0.45, label=f"{LABELS[sample]}" if low == 0.0 else None,
            )
            axes[0].plot(xs, pred, ls=":", lw=1.6, color=COLORS[sample], alpha=0.9,
                         label="card declaration" if (low == 0.0 and sample == "jpsi") else None)
    # the declared resolution depends only on (pT, |eta|): one curve per bin
    for index, (low, high, _a, _b) in enumerate(EFFICIENCY_BINS):
        pt_grid = np.logspace(math.log10(2.0), math.log10(60.0), 120)
        eta_mid = 0.5 * (low + high)
        axes[1].plot(
            pt_grid,
            np.sqrt(np.log1p(card_r(pt_grid, np.full_like(pt_grid, eta_mid)) ** 2)),
            ls="-", lw=1.8, color=f"C{index}", label=ETA_LABELS[index],
        )
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"truth single-muon $p_T$ [GeV]")
    axes[0].set_ylabel(r"$\sigma(\log p_T^{reco}/p_T^{truth})$")
    axes[0].set_title("measured conditional width vs the card's declared $\\sqrt{a^2+(b p_T)^2}$")
    axes[0].legend(frameon=False, fontsize=8, ncol=2)
    axes[0].grid(alpha=0.25, which="both")
    axes[1].set_xscale("log")
    axes[1].set_xlabel(r"truth single-muon $p_T$ [GeV]")
    axes[1].set_ylabel(r"declared $s(p_T,\eta)$")
    axes[1].set_title("declared resolution per $|\\eta|$ bin (what must be reproduced)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25, which="both")
    fig.tight_layout()
    fig.savefig(out / "fig1_response_vs_pt.png", dpi=150)
    plt.close(fig)


def fig_z_distribution(data, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    grid = np.linspace(-6, 6, 241)
    normal = np.exp(-0.5 * grid ** 2) / math.sqrt(2 * math.pi)
    for sample in SAMPLES:
        stats = z_scores(
            data[sample]["truth"][:].astype(np.float64),
            data[sample]["reco"][:].astype(np.float64),
            data[sample]["match_status"][:],
        )
        axes[0].hist(stats["z"], bins=grid, density=True, histtype="step", lw=1.4,
                     color=COLORS[sample], label=f"{LABELS[sample]} (std {np.std(stats['z'], ddof=1):.3f})")
    axes[0].plot(grid, normal, color="black", ls=":", lw=1.6, label=r"declared $N(0,1)$")
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"$z = (\log p_T^{reco}/p_T^{truth} + s^2/2)/s$")
    axes[0].set_ylabel("density")
    axes[0].set_title("pilot card: the declared conditional response is reproduced")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)

    for sample, tag in (("misspec_z", "misspec"), ("misspec_jpsi", "misspec")):
        stats = z_scores(
            data[sample]["truth"][:].astype(np.float64),
            data[sample]["reco"][:].astype(np.float64),
            data[sample]["match_status"][:],
        )
        axes[1].hist(stats["z"], bins=grid, density=True, histtype="step", lw=1.4,
                     alpha=0.85, color="tab:orange" if sample == "misspec_z" else "tab:purple",
                     label=f"{sample} (std {np.std(stats['z'], ddof=1):.3f})")
    axes[1].plot(grid, normal, color="black", ls=":", lw=1.6, label=r"declared $N(0,1)$")
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$z$")
    axes[1].set_ylabel("density")
    axes[1].set_title("misspecified card: detected at 120-138$\\sigma$ in width")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig2_z_distribution.png", dpi=150)
    plt.close(fig)


def fig_controls(audit: dict, out: Path) -> None:
    entries = audit["control_matrix"]["z"]
    order = ["card", "delphes_reco", "correlated_30pct", "bias_1pct", "width_0.5",
             "width_1.5", "bias_2pct", "eta_flat_2.5pct", "width_2.0", "identity", "shuffle"]
    order = [name for name in order if name in entries]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    for axis, key, error_key, nominal, title, xlabel in (
        (axes[0], "z_std", "z_std_rel_error", 1.0, r"width test: $\sigma(z)$ per control", r"$\sigma(z)$"),
        (axes[1], "corr_z", None, 0.0, r"factorisation test: corr$(z_1,z_2)$ per control", r"corr$(z_1,z_2)$"),
    ):
        values, errors, colors, names = [], [], [], []
        for name in order:
            block = entries[name]
            value = block.get(key)
            if value is None or not math.isfinite(value):
                continue
            if key == "corr_z":
                error = 3.0 * block.get("corr_z_error", 0.0)
                significant = bool(abs(value) > error)
            else:
                # sigma(z) has a known sampling error: SE = 1/sqrt(2(N-1))
                n = max(int(block.get("n", 0)), 2)
                error = 3.0 / math.sqrt(2 * (n - 1))
                significant = bool(abs(value - nominal) > error)
            values.append(value)
            errors.append(error)
            colors.append("tab:red" if significant else "tab:green")
            names.append(name)
        y = np.arange(len(names))
        axis.barh(y, values, color=colors, alpha=0.75, height=0.65)
        axis.errorbar(values, y, xerr=errors, fmt="none", ecolor="black", elinewidth=0.8, capsize=2)
        axis.axvline(nominal, color="black", lw=0.9, ls=":")
        axis.set_yticks(y)
        axis.set_yticklabels(names, fontsize=8)
        axis.invert_yaxis()
        axis.set_xlabel(xlabel)
        axis.set_title(title)
        axis.grid(alpha=0.25, axis="x")
        if key == "z_std":
            axis.set_xscale("symlog", linthresh=0.05)
            axis.set_xlim(0, max(values) * 1.3)
        else:
            axis.set_xlim(min(min(values) * 1.4, -0.05), max(values) * 1.2)
    axes[0].text(0.98, 0.02, "green = consistent with the declaration, red = detected (3$\\sigma$)",
                 transform=axes[0].transAxes, ha="right", va="bottom", fontsize=8, alpha=0.8)
    axes[1].text(0.98, 0.02, "the decisive case is correlated_30pct: width test silent, correlation test fires",
                 transform=axes[1].transAxes, ha="right", va="bottom", fontsize=8, alpha=0.8)
    fig.tight_layout()
    fig.savefig(out / "fig3_control_matrix.png", dpi=150)
    plt.close(fig)


def fig_mass_residual(data, stats_by_sample, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    grid = np.linspace(-5, 5, 161)
    normal = np.exp(-0.5 * grid ** 2) / math.sqrt(2 * math.pi)
    for sample in SAMPLES:
        stats = stats_by_sample[sample]
        s_pairs = stats["s"].reshape(-1, 2)
        sigma = 0.5 * np.sqrt((s_pairs ** 2).sum(axis=1))
        delta = np.log(stats["mass_reco"] / stats["mass_true"])
        axes[0].hist(delta / sigma, bins=grid, density=True, histtype="step", lw=1.5,
                     color=COLORS[sample], label=LABELS[sample])
        axes[1].hist(delta, bins=np.linspace(-0.08, 0.08, 161), density=True, histtype="step", lw=1.5,
                     color=COLORS[sample],
                     label=f"{LABELS[sample]}: RMS {np.sqrt(np.mean(delta ** 2)) * 100:.1f}%")
    axes[0].plot(grid, normal, color="black", ls=":", lw=1.6, label=r"declared $N(0,1)$")
    axes[0].set_xlabel(r"$\Delta\log m \, / \, 0.5\sqrt{s_1^2+s_2^2}$")
    axes[0].set_ylabel("density")
    axes[0].set_title("pair mass residual in units of the per-event prediction")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$\log(m_{reco}/m_{truth})$")
    axes[1].set_ylabel("density")
    axes[1].set_title("relative dimuon mass response (8-32 GeV window and the $Z$)")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "fig4_mass_residual.png", dpi=150)
    plt.close(fig)


def fig_replica_floor(data, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
    grid = np.linspace(0.4, 1.6, 121)
    for sample in SAMPLES:
        key = f"replay_{sample}"
        if key not in data:
            continue
        truth = data[key]["truth"][:].astype(np.float64)
        reco = data[key]["reco"][:].astype(np.float64)
        status = data[key]["match_status"][:]
        replicas = reco.shape[0]
        pt_true, eta_true = kinematics(truth)
        s = np.sqrt(np.log1p(card_r(pt_true, np.abs(eta_true)) ** 2))
        ratios = np.full((replicas, len(truth), 2), np.nan)
        for index in range(replicas):
            pt_reco, _ = kinematics(reco[index])
            with np.errstate(divide="ignore", invalid="ignore"):
                ratios[index] = np.log(pt_reco / pt_true)
        valid = (status == 0)[:, :, None] & np.isfinite(ratios)
        counts = valid.sum(axis=0)
        within = np.where(counts > 1, np.nanstd(np.where(valid, ratios, np.nan), axis=0, ddof=1), np.nan) / s
        values = within[np.isfinite(within)]
        axes[0].hist(values, bins=grid, density=True, histtype="step", lw=1.6,
                     color=COLORS[sample],
                     label=f"{LABELS[sample]}: mean {values.mean():.4f}, spread {values.std():.3f}")
        expected = 1.0 / math.sqrt(2 * (replicas - 1))
        axes[1].text(0.05, 0.95 - 0.12 * SAMPLES.index(sample),
                     f"{LABELS[sample]}: {replicas} replicas, {len(values)} muons, "
                     f"mean {values.mean():.4f} +/- {values.std() / math.sqrt(len(values)):.4f}, "
                     f"expected per-event spread {expected:.3f}",
                     transform=axes[1].transAxes, fontsize=9, va="top")
    axes[0].axvline(1.0, color="black", ls=":", lw=1.2)
    axes[0].set_xlabel(r"within-event $\sigma(\log p_T^{reco}/p_T^{truth}) \, / \, s_{card}$")
    axes[0].set_ylabel("density")
    axes[0].set_title("fixed-truth replay: per-event width vs the declaration")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].grid(alpha=0.25)
    axes[1].axis("off")
    axes[1].set_title("64 independent detector draws per truth event")
    fig.tight_layout()
    fig.savefig(out / "fig5_replica_floor.png", dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--audit", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "pilot_audit.json")
    parser.add_argument("--output-dir", type=Path, default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "figures")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit = json.loads(args.audit.read_text(encoding="utf-8"))

    with h5py.File(args.package.expanduser().resolve(), "r") as data:
        stats_by_sample = {
            sample: z_scores(
                data[sample]["truth"][:].astype(np.float64),
                data[sample]["reco"][:].astype(np.float64),
                data[sample]["match_status"][:],
            )
            for sample in SAMPLES
        }
        fig_response(data, stats_by_sample, args.output_dir)
        fig_z_distribution(data, args.output_dir)
        fig_mass_residual(data, stats_by_sample, args.output_dir)
        fig_replica_floor(data, args.output_dir)
    fig_controls(audit, args.output_dir)

    for path in sorted(args.output_dir.glob("*.png")):
        print(f"{path.name}: {path.stat().st_size / 1e3:.0f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
