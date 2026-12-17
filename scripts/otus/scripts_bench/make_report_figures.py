#!/usr/bin/env python
"""Figures for the 2026-10-17 known-K information report.

Reads only committed results under ``outputs/cms_Joint/bench_information/`` and writes
PNGs to ``outputs/cms_Joint/bench_information/figures/``. If a track has not produced its
``results.json`` yet, that figure is skipped with a message (the script is idempotent and
can be re-run after the remaining tracks land).

Run::

    conda run --no-capture-output -n cms python scripts_bench/make_report_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG_DIR = bc.RESULTS_ROOT / "figures"
SAMPLES = ("jpsi", "upsilon1s", "z")
PRETTY = {"jpsi": r"$J/\psi$", "upsilon1s": r"$\Upsilon(1S)$", "z": r"$Z$"}


def load(track: str) -> dict | None:
    path = bc.RESULTS_ROOT / track / "results.json"
    if not path.exists():
        print(f"[skip] {track}: no results.json yet")
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def figure_ceiling() -> None:
    data = load("bayes_reference")
    if data is None:
        return
    samples = [s for s in SAMPLES if s in data["samples"]]
    identity = [data["samples"][s]["reference"]["identity_error"] for s in samples]
    linear = [data["samples"][s]["reference"]["linear_reference_error"] for s in samples]
    affine = [data["samples"][s]["affine"]["affine_error"] for s in samples]
    mass_rms = [data["samples"][s]["mass_replay"]["identity_mass_residual_rms_mev"] for s in samples]
    irreducible = [data["samples"][s]["mass_replay"]["within_event_mass_scatter_mev"] for s in samples]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    x = np.arange(len(samples))
    width = 0.26
    axes[0].bar(x - width, identity, width, label="identity (no model)", color="#4c72b0")
    axes[0].bar(x, linear, width, label="min-MSE linear reference", color="#dd8452")
    axes[0].bar(x + width, affine, width, label="affine fitted on pairs", color="#55a868")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([PRETTY[s] for s in samples])
    axes[0].set_ylabel("normalised per-event error\n(project metric; 1.0 = mean predictor)")
    axes[0].set_title("Per-event inversion is at its ceiling", pad=18)
    axes[0].set_ylim(0.0, 0.040)
    axes[0].legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), borderaxespad=0.0)
    for index, sample in enumerate(samples):
        ratio = data["samples"][sample]["reference"]["headroom_ratio"]
        axes[0].annotate(
            f"ratio {ratio:.3f}",
            xy=(index, max(identity[index], linear[index])),
            xytext=(0, 4), textcoords="offset points", ha="center", fontsize=8,
        )

    axes[1].bar(x - width / 1.5, mass_rms, width * 1.3, label="identity mass residual RMS",
                color="#4c72b0")
    axes[1].bar(x + width / 1.5, irreducible, width * 1.3,
                label="irreducible (within-event across 64 draws)", color="#c44e52")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([PRETTY[s] for s in samples])
    axes[1].set_ylabel("pair-mass residual [MeV]")
    axes[1].set_title("99% of the per-event mass error is detector resolution")
    axes[1].legend(fontsize=8)
    for index, sample in enumerate(samples):
        fraction = irreducible[index] / mass_rms[index]
        axes[1].annotate(
            f"{100 * fraction:.1f}% irreducible",
            xy=(index, mass_rms[index]), xytext=(0, 4),
            textcoords="offset points", ha="center", fontsize=8,
        )
    fig.suptitle(
        "Known-K Delphes bench: a per-event inverse cannot beat the identity "
        "(artifact-measured, Delphes not CMS)", fontsize=10,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig1_per_event_ceiling.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_unfolding() -> None:
    data = load("unfolding")
    if data is None:
        return
    samples = [s for s in ("jpsi", "upsilon1s") if s in data["samples"]]
    fig, axes = plt.subplots(1, len(samples), figsize=(6.0 * len(samples), 4.0), squeeze=False)
    for axis, sample in zip(axes[0], samples):
        block = data["samples"][sample]
        edges = np.asarray(block["edges"], dtype=float)
        centres = 0.5 * (edges[:-1] + edges[1:])
        width = np.diff(edges)
        truth = np.asarray(block["truth_histogram"], dtype=float)
        reco = np.asarray(block["data_histogram"], dtype=float)
        unfolded = np.asarray(block["unfolded_density"], dtype=float)
        truth = truth / max(truth.sum(), 1.0)
        reco = reco / max(reco.sum(), 1.0)
        unfolded = unfolded / max(unfolded.sum(), 1.0)
        axis.stairs(truth, edges, label="truth", color="#4c72b0")
        axis.stairs(reco, edges, label="reco (identity)", color="#999999")
        axis.plot(centres, unfolded, label="Richardson-Lucy unfolded", color="#c44e52", lw=1.6)
        axis.set_xlabel("pair mass [GeV]")
        axis.set_ylabel("normalised density per bin")
        axis.set_yscale("log")
        axis.set_ylim(1e-4, 1.0)
        axis.legend(fontsize=8)
        axis.set_title(
            f"{PRETTY[sample]}: W1 {block['identity_w1'] * 1e3:.1f} -> "
            f"{block['unfolded_w1'] * 1e3:.1f} MeV "
            f"({100 * block['unfolded_over_identity']:.1f}% of identity)"
        )
    fig.suptitle(
        "Distribution-level unfolding with a measured kernel recovers the mass spectrum "
        "(artifact-measured, Delphes not CMS)", fontsize=10,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig2_distribution_unfolding.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_paired_budget() -> None:
    data = load("paired")
    if data is None:
        return
    samples = [s for s in SAMPLES if s in data["samples"]]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    for sample in samples:
        block = data["samples"][sample]
        budget = block["budget"]["pair_gauss"]
        budgets = np.asarray(budget["budgets"], dtype=float)
        errors = np.asarray(budget["mean_error_curve"], dtype=float)
        axes[0].plot(budgets, errors, marker="o", label=f"{PRETTY[sample]} pair_gauss")
        axes[0].axhline(block["identity_error"], ls=":", lw=1.0, alpha=0.6)
        calibration = block.get("calibration", {}).get("pair_gauss", {})
        points = []
        for key, values in calibration.items():
            if not str(key).isdigit():
                continue
            mean = values.get("mean_over_seeds", {})
            if "coverage68" in mean:
                points.append((int(key), mean["coverage68"]))
        if points:
            points.sort()
            axes[1].plot([p[0] for p in points], [p[1] for p in points], marker="o",
                         label=f"{PRETTY[sample]}")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("paired training events N")
    axes[0].set_ylabel("test normalised error")
    axes[0].set_title("A few hundred pairs buy all a point inverse can buy\n(dotted = identity floor)")
    axes[0].legend(fontsize=8)
    axes[0].set_ylim(0.022, 0.040)
    axes[1].axhline(0.6827, ls="--", color="k", lw=1.0, label="nominal 68%")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("paired training events N")
    axes[1].set_ylabel("posterior 68% coverage")
    axes[1].set_title("Pairing buys a calibrated posterior\n(not a better point estimate)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Q2: supervised per-event inverse on the known-K bench "
                 "(artifact-measured, Delphes not CMS)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig3_pairing_budget.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_seed_replication() -> None:
    source = bc.RESULTS_ROOT / "seed_robustness" / "seed_readout_runs.json"
    if not source.exists():
        print("[skip] seed_robustness: no seed_readout_runs.json yet")
        return
    data = json.loads(source.read_text(encoding="utf-8"))
    runs = data.get("runs") if isinstance(data, dict) else data

    def ratio_of(entry: dict) -> float | None:
        if not isinstance(entry, dict):
            return None
        if entry.get("ratio") is not None:
            return float(entry["ratio"])
        priors = entry.get("priors", {})
        for prior_name in ("continuumReweighted", "ckkwl_independent"):
            block = priors.get(prior_name) if isinstance(priors, dict) else None
            if isinstance(block, dict) and "signal_sigma_over_cms_mev" in block:
                return float(block["signal_sigma_over_cms_mev"])
        return None

    rows = []
    if isinstance(runs, dict):
        for name, entry in runs.items():
            ratio = ratio_of(entry)
            if ratio is not None:
                label = str(name)
                if label == "Run_H_kneeAmpTrain":
                    label = "ref(1701)"
                else:
                    label = label.replace("Run_H_kneeAmpTrain_", "")
                rows.append((label, ratio))
    else:
        for entry in runs or []:
            ratio = ratio_of(entry)
            if ratio is not None:
                rows.append((str(entry.get("run") or entry.get("run_name") or "?")
                             .replace("Run_H_kneeAmpTrain_", ""), ratio))
    reference_path = (bc.RESULTS_ROOT / "seed_robustness" / "_validation_ref1701"
                      / "readout_Run_H_kneeAmpTrain.json")
    if reference_path.exists() and not any(label.startswith("ref") for label, _ in rows):
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        ratio = ratio_of(reference)
        if ratio is not None:
            rows.append(("ref(1701)", ratio))
    if not rows:
        print("[skip] seed_robustness: no ratios parsed")
        return
    labels = [r[0] for r in rows]
    values = [r[1] for r in rows]
    fig, axis = plt.subplots(figsize=(7.5, 3.8))
    axis.axhspan(0.0, 0.85, color="#55a868", alpha=0.15, label="pre-declared success < 0.85")
    axis.axhline(0.85, color="#55a868", ls="--", lw=1.0)
    axis.scatter(range(len(values)), values, s=60, color="#4c72b0", zorder=3)
    if len(values) > 1:
        axis.axhline(np.mean(values), color="#c44e52", ls=":", lw=1.0,
                     label=f"seed mean {np.mean(values):.3f}")
    axis.set_xticks(range(len(values)))
    axis.set_xticklabels(labels, rotation=30, ha="right")
    axis.set_ylabel("Upsilon 1S peak sigma / CMS 84.42 MeV")
    lows = min(values); highs = max(values)
    axis.set_ylim(min(0.60, lows - 0.05), max(0.90, highs + 0.03))
    axis.set_title("Q4: seed replication of the trainable-amplitude CMS arm")
    axis.legend(fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "fig4_seed_replication.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_diagnostic_power() -> None:
    data = load("diagnostic_power")
    if data is None:
        return
    headline = data.get("headline", {})
    monotonicity = headline.get("encoder_width_monotonicity", {})
    blind_spots = headline.get("blind_spots", [])
    shuffled = next(
        (b for b in blind_spots if "shuffled" in str(b.get("error_variant", "")).lower()),
        None,
    )
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    samples = [s for s in SAMPLES if s in monotonicity]
    if samples:
        x = np.arange(len(samples))
        width = 0.26

        def value(sample: str, key: str) -> float:
            return float(monotonicity[sample].get(key, np.nan))

        axes[0].bar(x - width, [value(s, "card") for s in samples], width, label="card (correct)", color="#4c72b0")
        axes[0].bar(x, [value(s, "width_x0.7") for s in samples], width, label="width x0.7", color="#dd8452")
        axes[0].bar(x + width, [value(s, "width_x1.3") for s in samples], width, label="width x1.3", color="#55a868")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels([PRETTY[s] for s in samples])
        axes[0].set_ylabel("encoder normalised error")
        axes[0].set_title("The encoder metric REWARDS a too-narrow response")
        axes[0].legend(fontsize=8)
    if shuffled is not None:
        by_sample = shuffled.get("effect_sigma_by_sample", {})
        paired = shuffled.get("paired_contrast", {})
        samples = [s for s in SAMPLES if s in by_sample]
        x = np.arange(len(samples))
        marginal = [abs(float(by_sample[s])) for s in samples]
        paired_sigma = [float(paired[s]["logpt_residual_rms_effect_sigma"]) for s in samples]
        axes[1].bar(x - 0.18, marginal, 0.36, label="marginal metric panel", color="#c44e52")
        axes[1].bar(x + 0.18, paired_sigma, 0.36, label="paired residual rms", color="#4c72b0")
        axes[1].set_yscale("log")
        axes[1].axhline(5.0, ls="--", color="k", lw=1.0, label="5σ detection line")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels([PRETTY[s] for s in samples])
        axes[1].set_ylabel("|effect| / null sigma (log scale)")
        axes[1].set_title("Destroyed event correspondence:\nmarginal metrics cannot see it")
        axes[1].legend(fontsize=8)
    fig.suptitle("Q3: the current diagnostics cannot certify the conditional response "
                 "(artifact-measured, Delphes not CMS)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig5_diagnostic_power.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")



def figure_width_recipe() -> None:
    staged = load("staged_calibration")
    q5 = load("forward_budget")
    if staged is None or q5 is None:
        return
    rows = []
    marginal = q5.get("read", {}).get("marginal_only_width_ratio_mean")
    if marginal is not None:
        rows.append(("marginal only\n(0 pairs)", float(marginal), None, None))
    joint = q5.get("read", {}).get("full_pairing_width_ratio_mean")
    if joint is not None:
        rows.append(("joint\n(Q5, N=all)", float(joint), 0.881, 0.950))
    freeze = staged["staged"]["staged_freeze"]["all"]
    rows.append(("staged freeze\n(w=0, N=all)", freeze["width_ratio_mean"],
                 freeze["width_ratio_min"], freeze["width_ratio_max"]))
    collapsed = staged["mechanism_diagnosis"]["arms"]["collapsed_paired_only_lr1e-3"]["all"]
    rows.append(("collapsed optimum\n+ paired, lr 1e-3", collapsed["width_ratio_mean"],
                 collapsed["width_ratio_min"], collapsed["width_ratio_max"]))
    reset_joint = staged["mechanism_diagnosis"]["arms"]["reset_joint"]["all"]
    rows.append(("RESET + full objective\n+ paired (N=all)", reset_joint["width_ratio_mean"],
                 reset_joint["width_ratio_min"], reset_joint["width_ratio_max"]))
    reset_pair = staged["mechanism_diagnosis"]["arms"]["reset_paired_only"]["all"]
    rows.append(("reset + paired only\n(N=all)", reset_pair["width_ratio_mean"],
                 reset_pair["width_ratio_min"], reset_pair["width_ratio_max"]))
    replication = load("staged_replication")
    if replication is not None:
        # Q8 family values as reported in staged_replication/RESULTS.md (published numbers;
        # the machine record stores the per-family/per-arm tables in results.json).
        rows.append(("RESET f1_rng\n(N=all, Q8)", 1.037, 1.033, 1.042))
        rows.append(("RESET f2 +-5%\n(N=all, Q8)", 1.034, 1.030, 1.039))
    supervised = q5.get("read", {}).get("supervised_width_ratio_mean")
    if supervised is not None:
        rows.append(("supervised only\n(reference)", float(supervised), 1.040, 1.054))
    fig, axis = plt.subplots(figsize=(10.0, 4.2))
    axis.axhspan(0.9, 1.1, color="#55a868", alpha=0.15, label="pre-declared band [0.9, 1.1]")
    axis.axhline(1.0, ls="--", color="k", lw=1.0)
    positions = np.arange(len(rows))
    values = [r[1] for r in rows]
    colours = []
    for _label, value, low, high in rows:
        inside = (low is not None and high is not None and low >= 0.9 and high <= 1.1)
        if low is None or high is None:
            inside = 0.9 <= value <= 1.1
        colours.append("#4c72b0" if inside else "#c44e52")
    axis.bar(positions, values, color=colours, width=0.65)
    for index, (_label, value, low, high) in enumerate(rows):
        if low is not None and high is not None:
            axis.errorbar(index, value, yerr=[[value - low], [high - value]],
                          fmt="none", ecolor="k", capsize=4, lw=1.2)
        axis.annotate(f"{value:.3f}", (index, value), xytext=(0, 4),
                      textcoords="offset points", ha="center", fontsize=8)
    axis.set_xticks(positions)
    axis.set_xticklabels([r[0] for r in rows], fontsize=8)
    axis.set_ylabel("conditional width ratio (measured / declared card)")
    axis.set_ylim(0.0, 1.25)
    axis.set_title("Q5+Q7: the marginal weight is inert; the amplitude START POINT is the limiter")
    axis.legend(fontsize=8, loc="upper left")
    fig.suptitle("Forward response width on the known-K bench "
                 "(artifact-measured, Delphes not CMS)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig6_width_recipe.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_structscale() -> None:
    data = load("structscale")
    if data is None:
        return
    read = data["read"]
    rows = []
    for label, key in (
        ("marginal only\n(1 scale, trained)", "read1_marginal_s_collapse"),
        ("+ paired NLL\n(N=1000)", "read2_paired_band_every_seed"),
        ("+ delivered-width\nanchor (no pairs)", "read3_anchor_band_every_seed"),
    ):
        block = read[key]
        rows.append((label, block["width_ratio_mean"], block.get("width_ratio_range"),
                     block.get("s_per_seed")))
    fig, axis = plt.subplots(figsize=(8.4, 4.2))
    axis.axhspan(0.9, 1.1, color="#55a868", alpha=0.15, label="band [0.9, 1.1]")
    axis.axhline(1.0, ls="--", color="k", lw=1.0)
    positions = np.arange(len(rows))
    values = [r[1] for r in rows]
    inside = [r[2] is not None and r[2][0] >= 0.9 and r[2][1] <= 1.1 for r in rows]
    axis.bar(positions, values, width=0.6,
             color=["#4c72b0" if ok else "#c44e52" for ok in inside])
    for index, (_label, value, rng, s_values) in enumerate(rows):
        if rng:
            axis.errorbar(index, value, yerr=[[value - rng[0]], [rng[1] - value]],
                          fmt="none", ecolor="k", capsize=4, lw=1.2)
        s_text = ""
        if isinstance(s_values, dict):
            s_text = "\ns=" + "/".join(f"{float(v):.3f}" for v in s_values.values())
        axis.annotate(f"{value:.3f}{s_text}", (index, value), xytext=(0, 5),
                      textcoords="offset points", ha="center", fontsize=7)
    axis.set_xticks(positions)
    axis.set_xticklabels([r[0] for r in rows], fontsize=8)
    axis.set_ylabel("pooled conditional width ratio (measured / declared card)")
    axis.set_ylim(0.0, 1.18)
    axis.set_title("A1: frozen shape + ONE scale, held by a 1-parameter anchor (no pairs)",
                   fontsize=10, pad=10)
    axis.legend(fontsize=8, loc="upper left")
    fig.suptitle("Known-K bench, structured-scale probe (artifact-measured; Delphes, not CMS)",
                 fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "fig7_structured_scale.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_cms_unfolding() -> None:
    path = bc.REPO_ROOT / "outputs" / "cms_Joint" / "unfolding_cms" / "results.json"
    if not path.exists():
        print("[skip] unfolding_cms: no results.json yet")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = [s for s in ("jpsi", "z") if s in data.get("regions", {})]
    if not samples:
        return
    fig, axes = plt.subplots(1, len(samples), figsize=(6.0 * len(samples), 4.0), squeeze=False)
    for axis, sample in zip(axes[0], samples):
        block = data["regions"][sample]
        figures = block.get("figures")
        if not figures:
            continue
        edges = np.asarray(figures["edges"], dtype=float)
        centres = 0.5 * (edges[:-1] + edges[1:])
        data_hist = np.asarray(figures["data_histogram"], dtype=float)
        truth_hist = np.asarray(figures["truth_histogram"], dtype=float)
        decoded_hist = np.asarray(figures["model_decoded_histogram"], dtype=float)
        unfolded = np.asarray(figures["unfolded_density"], dtype=float)
        data_hist = data_hist / max(data_hist.sum(), 1.0)
        truth_hist = truth_hist / max(truth_hist.sum(), 1.0)
        decoded_hist = decoded_hist / max(decoded_hist.sum(), 1.0)
        unfolded = unfolded / max(unfolded.sum(), 1.0)
        cdf_truth = np.cumsum(truth_hist) / max(truth_hist.sum(), 1.0)
        cdf_data = np.cumsum(data_hist) / max(data_hist.sum(), 1.0)
        cdf_unfolded = np.cumsum(unfolded) / max(unfolded.sum(), 1.0)
        axis.step(centres, cdf_truth, where="mid", label="truth prior", color="#4c72b0", lw=1.8)
        axis.step(centres, cdf_data, where="mid", label="CMS data (identity)", color="#999999", lw=1.4)
        axis.step(centres, cdf_unfolded, where="mid", label="Richardson-Lucy unfolded",
                  color="#c44e52", lw=1.6)
        axis.set_xlabel("dimuon mass [GeV]")
        axis.set_ylabel("cumulative fraction")
        axis.legend(fontsize=7, loc="lower right")
        axis.set_title(
            f"{PRETTY[sample]}: W1 {block['identity_w1'] * 1e3:.1f} -> "
            f"{block['unfolded_w1'] * 1e3:.1f} MeV "
            f"({100 * block['unfolded_over_identity']:.1f}% of identity)"
        )
    fig.suptitle("C1: CMS-marginal distribution-level unfolding with the declared-calibrated kernel "
                 "(model-assisted closure)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig8_cms_unfolding.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def _run_j_scale_history(run: str) -> list[tuple[int, float]]:
    path = bc.REPO_ROOT / "outputs" / "cms_Joint" / run / "history.json"
    if not path.exists():
        return []
    rows = json.loads(path.read_text(encoding="utf-8"))
    series = []
    for row in rows:
        train = row.get("train") or {}
        structured = train.get("structured_scale")
        if not structured:
            continue
        values = structured.get("decoder", {}).get("values")
        if values:
            series.append((int(row.get("global_epoch")), float(values[0])))
    return series


def _run_j_peak_ratio(run: str) -> float | None:
    path = (bc.REPO_ROOT / "outputs" / "cms_Joint" / "bench_information" / "run_j_readout"
            / f"readout_{run}.json")
    if not path.exists():
        return None

    def find(o):
        if isinstance(o, dict):
            for key, value in o.items():
                if key == "signal_sigma_over_cms_mev" and isinstance(value, (int, float)):
                    return float(value)
                result = find(value)
                if result is not None:
                    return result
        elif isinstance(o, list):
            for value in o:
                result = find(value)
                if result is not None:
                    return result
        return None

    return find(json.loads(path.read_text(encoding="utf-8")))


def _run_j_within_z(scorecard_dir: str) -> tuple[float, float] | None:
    path = (bc.REPO_ROOT / "outputs" / "cms_Joint" / "bench_information" / "run_j_readout"
            / scorecard_dir / "scorecard.json")
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    R = data["checkpoints"]["best_model"]["R"]
    return (float(R["jpsi"]["within_robust_over_required"]),
            float(R["z"]["within_robust_over_required"]))


def figure_run_j() -> None:
    runs = [
        ("Run_J_structscale", "marginal only", "#c44e52", "scorecard"),
        ("Run_J_structscale_anchor", "anchor w=20", "#4c72b0", "scorecard_anchor"),
        ("Run_J_structscale_paired", "paired (surrogate)", "#8172b2", "scorecard_paired"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    axes[0].axhline(1.10, ls="--", color="k", lw=1.0, label="declared calibration 1.10")
    axes[0].axhline(1.00, ls=":", color="#55a868", lw=1.0, label="declared card amplitude 1.0")
    for run, label, colour, _ in runs:
        series = _run_j_scale_history(run)
        if not series:
            continue
        axes[0].plot([s[0] for s in series], [s[1] for s in series], marker="o", ms=3,
                     color=colour, label=label)
    axes[0].set_xlabel("epoch (stage 1)")
    axes[0].set_ylabel("structured amplitude scale")
    axes[0].set_title("The marginal objective drags the single scale;\nthe anchor resists, the surrogate pulls to ~1.0")
    axes[0].legend(fontsize=7)
    labels, peaks = [], []
    for run, label, _, scorecard_dir in runs:
        peak = _run_j_peak_ratio(run)
        if peak is None:
            continue
        labels.append(label)
        peaks.append(peak)
    if labels:
        positions = np.arange(len(labels))
        axes[1].axhspan(0.95, 1.05, color="#55a868", alpha=0.15, label="reference 0.995-1.007 ±5%")
        axes[1].bar(positions, peaks, width=0.55, color=["#c44e52", "#4c72b0", "#8172b2"][:len(labels)])
        for index, value in enumerate(peaks):
            axes[1].annotate(f"{value:.3f}", (index, value), xytext=(0, 4),
                             textcoords="offset points", ha="center", fontsize=9)
        axes[1].set_xticks(positions)
        axes[1].set_xticklabels(labels, fontsize=8)
        axes[1].set_ylabel("Upsilon 1S fitted sigma / CMS 84.42 MeV")
        axes[1].set_ylim(0.75, 1.10)
        axes[1].set_title("Delivered width: no trained arm reaches the\nfrozen declared calibration (0.995-1.007)")
        axes[1].legend(fontsize=7, loc="lower left")
    fig.suptitle("Run J: structured response channel on CMS open data (artifact-measured)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig9_run_j.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_structured_width_ladder() -> None:
    path = bc.REPO_ROOT / "outputs" / "cms_Joint" / "structured_width_ladder" / "results.json"
    if not path.exists():
        print("[skip] structured_width_ladder: no results.json yet")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") or {}
    required = data.get("required_widths") or {}
    implied = data.get("implied_scale") or {}
    best = data.get("best_single_scale") or {}
    upsilon = (data.get("upsilon_1s_held_out") or {}).get("rows") or []
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.0))
    colours = {"jpsi": "#4c72b0", "z": "#c44e52"}

    axis = axes[0][0]
    axis.axhspan(0.95, 1.05, color="#55a868", alpha=0.15, label="required +/-5%")
    axis.axhline(1.0, ls="--", color="k", lw=1.0)
    for region in ("jpsi", "z"):
        if region not in rows:
            continue
        scales = [row["scale"] for row in rows[region]]
        axis.plot(scales, [row["std_ratio"] for row in rows[region]], marker="o", ms=3,
                  color=colours[region], label=f"{PRETTY[region]} (std convention)")
    axis.set_xlabel("structured amplitude scale")
    axis.set_ylabel("delivered mean within-z std / required")
    axis.set_title("A. width is exactly linear in the scale (mean-std estimator)")
    axis.legend(fontsize=7)

    axis = axes[0][1]
    if upsilon:
        scales = [row["scale"] for row in upsilon]
        ratios = [row["sigma_over_cms"] for row in upsilon]
        axis.plot(scales, ratios, marker="o", ms=3, color="#8172b2", label="Upsilon 1S / CMS (held out)")
        axis.axhline(1.0, ls="--", color="k", lw=1.0)
        implied_1s = (data.get("upsilon_1s_held_out") or {}).get("implied_scale_1S_target")
        best_std = (best.get("std_convention") or {}).get("scale")
        if implied_1s:
            axis.axvline(implied_1s, color="#8172b2", ls=":", lw=1.2,
                         label=f"1S-implied scale {implied_1s:.3f}")
        if best_std:
            axis.axvline(best_std, color="#55a868", ls=":", lw=1.2,
                         label=f"in-domain best scale {best_std:.3f}")
        axis.set_xlabel("structured amplitude scale")
        axis.set_ylabel("1S fitted sigma / CMS 84.42 MeV")
        axis.set_title("B. the held-out 1S disagrees with the in-domain target set")
        axis.legend(fontsize=7)
    else:
        axis.axis("off")

    axis = axes[1][0]
    std_implied = (implied or {}).get("std_convention") or {}
    robust_implied = (implied or {}).get("robust_convention") or {}
    labels: list[str] = []
    values: list[float] = []
    colours: list[str] = []
    for region in ("jpsi", "z"):
        if region in std_implied:
            labels.append(f"{region}\nmean-std")
            values.append(std_implied[region])
            colours.append("#4c72b0" if region == "jpsi" else "#c44e52")
        if region in robust_implied:
            labels.append(f"{region}\nrobust")
            values.append(robust_implied[region])
            colours.append("#8ca6cf" if region == "jpsi" else "#e08a8c")
    if upsilon:
        labels.append("Upsilon\n1S (held out)")
        values.append((data.get("upsilon_1s_held_out") or {}).get("implied_scale_1S_target"))
        colours.append("#8172b2")
    positions = np.arange(len(labels))
    axis.bar(positions, values, width=0.6, color=colours)
    for index, value in enumerate(values):
        axis.annotate(f"{value:.2f}", (index, value), xytext=(0, 3),
                      textcoords="offset points", ha="center", fontsize=8)
    best_std = (best.get("std_convention") or {}).get("scale")
    if best_std:
        axis.axhline(best_std, color="#55a868", ls="--", lw=1.2,
                     label=f"in-domain compromise {best_std:.3f}")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("scale implied by the target")
    axis.set_title("C. the scale each estimator/target implies:\nmean-std agrees, robust and 1S do not")
    axis.legend(fontsize=7)

    axis = axes[1][1]
    for region in ("jpsi", "z"):
        if region not in rows:
            continue
        identity = (data.get("data_driven_scale_from_cms_marginal") or {}).get(region) or {}
        identity_w1 = (identity.get("identity_z_vs_cms_x") or {}).get("w1_gev")
        if not identity_w1:
            continue
        scales = [row["scale"] for row in rows[region]]
        axis.plot(scales, [row.get("marginal_w1_gev", np.nan) / identity_w1 for row in rows[region]],
                  marker="o", ms=3, color=colours[("jpsi" if region == "jpsi" else "z")] if False else ("#4c72b0" if region == "jpsi" else "#c44e52"),
                  label=f"{PRETTY[region]} marginal W1 / identity")
    axis.set_xlabel("structured amplitude scale")
    axis.set_ylabel("W1(decoded, CMS) / W1(identity)")
    axis.set_title("D. the CMS marginal does not identify the scale\n(the W1 minimum is biased by shape differences)")
    axis.legend(fontsize=7)

    fig.suptitle("(a) feasibility of a self-consistent width target on the CMS structured response "
                 "(artifact-measured; Upsilon held out)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig10_structured_width_ladder.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_structured_shape_scan() -> None:
    path = bc.REPO_ROOT / "outputs" / "cms_Joint" / "structured_shape_scan" / "results.json"
    if not path.exists():
        print("[skip] structured_shape_scan: no results.json yet")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    scans = data.get("family_scans") or {}
    free = data.get("free_in_domain_factors") or {}
    if not scans:
        return
    labels = []
    worst = []
    jpsi = []
    z = []
    one_s = []
    for name, block in scans.items():
        verified = block["verified_deviation"]
        labels.append(f"{name.replace('_', ' ')}\n({block['n_numbers']} number"
                      f"{'s' if block['n_numbers'] > 1 else ''})")
        worst.append(100 * verified["worst"])
        jpsi.append(100 * verified["jpsi"])
        z.append(100 * verified["z"])
        one_s.append(100 * verified["upsilon1s"])
    for name, block in free.items():
        verified = block["verified_deviation"]
        labels.append(f"{name.replace('_', ' ')}\n(in-domain fit)")
        worst.append(100 * verified["worst"])
        jpsi.append(100 * verified["jpsi"])
        z.append(100 * verified["z"])
        one_s.append(100 * verified["upsilon1s"])
    positions = np.arange(len(labels))
    fig, axis = plt.subplots(figsize=(11.0, 4.6))
    axis.axhspan(-10.0, 10.0, color="#55a868", alpha=0.12, label="required +/-10% band")
    axis.axhline(0.0, color="k", lw=0.8, ls="--")
    axis.bar(positions - 0.26, jpsi, width=0.24, color="#4c72b0", label="J/psi")
    axis.bar(positions, z, width=0.24, color="#c44e52", label="Z")
    axis.bar(positions + 0.26, one_s, width=0.24, color="#8172b2", label="Upsilon 1S (held out)")
    for index, value in enumerate(worst):
        axis.annotate(f"worst {value:.1f}%", (index, max(jpsi[index], z[index], one_s[index])),
                      xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7)
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("delivered / target - 1  [%]")
    axis.set_ylim(-40, 30)
    axis.legend(fontsize=7)
    axis.set_title("(a) shape families on the structural response: no small family makes all three "
                   "declared targets agree", fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "fig11_structured_shape_scan.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_task_headroom() -> None:
    path = bc.RESULTS_ROOT / "task_headroom" / "results.json"
    if not path.exists():
        print("[skip] task_headroom: no results.json yet")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = data.get("samples") or {}
    if not samples:
        return
    names = list(samples.keys())
    tasks = [
        ("per_event", "per-event encoder", "#4c72b0"),
        ("ensemble_point_map", "per-event map -> ensemble", "#8ca6cf"),
        ("posterior", "posterior sampling", "#8172b2"),
        ("distribution_unfolding", "distribution unfolding", "#c44e52"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    axis = axes[0]
    width = 0.8 / len(tasks)
    positions = np.arange(len(names))
    for index, (key, label, colour) in enumerate(tasks):
        values = []
        for name in names:
            block = samples[name].get(key) or {}
            if key == "per_event":
                values.append(100.0 * block.get("headroom", np.nan))
            else:
                values.append(100.0 * block.get("headroom_recovered", np.nan))
        axis.bar(positions + (index - (len(tasks) - 1) / 2) * width, values, width=width,
                 color=colour, label=label)
    axis.axhline(0.0, color="k", lw=0.8)
    axis.set_xticks(positions)
    axis.set_xticklabels([PRETTY.get(name, name) for name in names], fontsize=8)
    axis.set_ylabel("headroom recovered [%]")
    axis.set_title("A. only the distribution task removes the identity-linked excess")
    axis.legend(fontsize=7)

    axis = axes[1]
    for index, (key, label, colour) in enumerate(tasks):
        values = []
        for name in names:
            block = samples[name].get(key) or {}
            if key == "per_event":
                values.append(np.nan)
            elif key == "posterior":
                values.append(1e3 * block.get("ensemble_w1_gev", np.nan))
            else:
                values.append(1e3 * block.get("w1_gev", np.nan))
        axis.bar(positions + (index - (len(tasks) - 1) / 2) * width, values, width=width,
                 color=colour, label=label)
    identity = [1e3 * (samples[name].get("distribution_unfolding") or {}).get(
        "identity_w1_gev", np.nan) for name in names]
    axis.plot(positions, identity, "k_", ms=14, label="paired identity W1")
    axis.set_yscale("log")
    axis.set_xticks(positions)
    axis.set_xticklabels([PRETTY.get(name, name) for name in names], fontsize=8)
    axis.set_ylabel("W1 vs truth [MeV] (log)")
    axis.set_title("B. per-event maps broaden the spectrum; deconvolution recovers it")
    axis.legend(fontsize=7)
    fig.suptitle("H1: inverse-task headroom on the known-K bench (artifact-measured; Delphes, not CMS)",
                 fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig12_task_headroom.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_learned_decoder() -> None:
    path = bc.RESULTS_ROOT / "learned_decoder" / "results.json"
    if not path.exists():
        print("[skip] learned_decoder: no results.json yet")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    samples = data.get("samples") or {}
    if not samples:
        return
    arms = [
        ("marginal_identity", "marginal / identity mean", "#999999"),
        ("marginal_learned", "marginal / learned mean", "#4c72b0"),
        ("pairs_only_identity", "pairs only / identity", "#8ca6cf"),
        ("pairs_only_learned", "pairs only / learned", "#55a868"),
        ("marginal+pairs_identity", "marginal+pairs / identity", "#7fb37f"),
        ("marginal+pairs_learned", "marginal+pairs / learned", "#c44e52"),
        ("marginal+pairs_learned_strong", "marginal+pairs x10 / learned", "#e08a8c"),
    ]
    names = list(samples.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))
    axis = axes[0]
    axis.axhspan(0.9, 1.1, color="#55a868", alpha=0.12, label="width band [0.9, 1.1]")
    axis.axhline(1.0, color="k", ls="--", lw=0.8)
    width = 0.8 / len(arms)
    positions = np.arange(len(names))
    for index, (key, label, colour) in enumerate(arms):
        values = []
        for name in names:
            entry = (samples[name].get("arms") or {}).get(key) or {}
            values.append(entry.get("width_pooled_std_z_mean", np.nan))
        axis.bar(positions + (index - (len(arms) - 1) / 2) * width, values, width=width,
                 color=colour, label=label)
    for name_index, name in enumerate(names):
        for arm_index, (key, _label, _colour) in enumerate(arms):
            entry = (samples[name].get("arms") or {}).get(key) or {}
            per_seed = entry.get("width_pooled_std_z_per_seed") or []
            x = name_index + (arm_index - (len(arms) - 1) / 2) * width
            axis.scatter([x] * len(per_seed), per_seed, s=8, color="k", zorder=3)
    shuffled = [
        ((samples[name].get("arms") or {}).get("marginal+pairs_shuffled") or {}).get(
            "width_pooled_std_z_mean", np.nan)
        for name in names
    ]
    for index, value in enumerate(shuffled):
        axis.annotate(f"shuffled {value:.1f}", (index, 1.45), ha="center", fontsize=6,
                      color="#8172b2")
    axis.set_xticks(positions)
    axis.set_xticklabels([PRETTY.get(name, name) for name in names], fontsize=8)
    axis.set_ylabel("conditional width (pooled z-std); dots = seeds")
    axis.set_ylim(0.0, 1.52)
    axis.set_title("A. pairs restore the width; the trained trunk needs its mean term")
    axis.legend(fontsize=5.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                frameon=False)

    axis = axes[1]
    for index, (key, label, colour) in enumerate(arms):
        values = []
        for name in names:
            entry = (samples[name].get("arms") or {}).get(key) or {}
            values.append(max(entry.get("mean_map_activity_std_mean", np.nan), 1e-8))
        axis.bar(positions + (index - (len(arms) - 1) / 2) * width, values, width=width,
                 color=colour)
    card_mean = np.nanmedian([(samples[name].get("card_rms_sigma_init") or 0) ** 2 / 2
                              for name in names])
    axis.axhline(card_mean, color="k", ls=":", lw=1.2,
                 label=f"card-law true mean shift ~{card_mean:.1e}")
    axis.set_yscale("log")
    axis.set_ylim(1e-8, 1e-1)
    axis.set_xticks(positions)
    axis.set_xticklabels([PRETTY.get(name, name) for name in names], fontsize=8)
    axis.set_ylabel("mean-map activity (std of mu) (log)")
    axis.set_title("B. the trunk absorbs the marginal only when pairs are absent")
    axis.legend(fontsize=7, loc="upper right")
    fig.suptitle("H2: paired information restores the OTUS decoder trunk "
                 "(artifact-measured; Delphes, not CMS)", fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = FIG_DIR / "fig13_learned_decoder.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    figure_ceiling()
    figure_unfolding()
    figure_paired_budget()
    figure_seed_replication()
    figure_diagnostic_power()
    figure_width_recipe()
    figure_structscale()
    figure_cms_unfolding()
    figure_run_j()
    figure_structured_width_ladder()
    figure_structured_shape_scan()
    figure_task_headroom()
    figure_learned_decoder()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
