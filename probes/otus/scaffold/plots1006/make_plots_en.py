"""English version of the status figures (writes into scaffold/plots1006/en/).

Same content and numbers as `make_plots.py`; only the text is English. See
`make_plots.py` for the provenance of every input number.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE / "en"
ROOT = HERE.parent.parent

OK = "#2b7a4b"
BAD = "#b3352f"
NEUTRAL = "#4a6fa5"
GREY = "#8d8d8d"
ORANGE = "#cf7a1f"

plt.rcParams.update(
    {
        "font.family": ["DejaVu Sans"],
        "font.size": 10,
        "axes.unicode_minus": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
    }
)

UPS_POS = {"1S": 20.5, "2S": 4.1, "3S": 6.0}
UPS_POS_DRIFT = 1.5
UPS_WIDTH = {"1S": 236.0, "2S": 278.0, "3S": 290.0}
UPS_REF, UPS_REF_ERR = 84.416, 3.118
LIT_ALL_ETA, LIT_INNER = (96.0, 2.0), (69.0, 2.0)

PER_EVENT = {
    "upstream OTUS": 3.3304,
    "identity": 1.0000,
    "ours (stage 2)": 0.9843,
    "ours (stage 1)": 0.9808,
    "oracle": 0.8099,
}
COV68, COV68_NULL = 0.0565, 0.6387
COV95, COV95_NULL = 0.1034, 0.8988
PULL, PULL_NULL = 20.40, 1.0499

DATA_STD, PRIOR_STD = 28.03, 14.93
TARGETS = {"std E\n(adopted 23.81)": 23.81, "robust F\n(30.02)": 30.02, "kernel fit\n(28.1)": 28.1}
KERNEL_ONLY_D3B = 34.1
KERNEL_IMPLIED = 33.97

TAIL_INIT, TAIL_FINAL = 8.1e-4, 1.75e-4
CORE_FLOOR = 1e-3
UPS_1S_DECODED_STD = 282.0
NOISE_MOVES = 15.0

KERNEL_RATIO = {
    "std E": {"J/psi": 1.022, "Z": 1.017},
    "std A": {"J/psi": 1.021, "Z": 1.005},
    "robust F": {"J/psi": 1.021, "Z": 1.008},
}
UPS_PRED = {"std E": 0.744, "std A": 0.886}
KERNEL_STD, KERNEL_ROBUST = 33.2, 29.9
KERNEL_STD_SHIPPED, KERNEL_ROBUST_SHIPPED = 34.87, 30.64
DATA_STD_JPSI, DATA_ROBUST_JPSI = 28.03, 29.97
MEDIAN_MUON_PT = {"J/psi": 13.14, "Z": 40.96, "Upsilon(1S)": 4.67}

REFUTED = [
    ("Learned amplitude\n(A2floor, no score)",
     "map spread must rise / stay constrained",
     "29.1 -> 32.8 -> 33.0 -> 15.1 MeV\ncontracts on its own",
     "FAIL"),
    ("Cycle decoupled from noise\n(A2.4)",
     "channel recovers, width carried by noise",
     "native width still 39.8-40.8 MeV\nselection score unchanged",
     "FAIL"),
    ("Heavier per-event weight\n(beta x 5, A2cycW5native)",
     "force the noise to carry the resolution",
     "width and conditional closure unchanged",
     "FAIL"),
    ("z-space cycle\n(D3)",
     "latent mass KS < 0.898 (identity)",
     "minimum 0.972, never below the\nidentity benchmark",
     "FAIL"),
    ("Strictly proper scoring rule\n(Run_H_SR)",
     "all 5 pre-declared criteria pass",
     "4/5 fail; score pinned at 91.5\n(all 8 coords clamped by the floor)",
     "FAIL"),
]


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path)
    plt.close(fig)
    print(f"[ok] {path.relative_to(ROOT)}")


def fig01_summary() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4))
    fig.suptitle(
        "Project status at a glance (2026-10-06): what works, what does not\n"
        "all numbers artifact-measured; see memory.md and docs/project_tree.md v2",
        fontsize=12.5, fontweight="bold",
    )

    ax = axes[0, 0]
    states = list(UPS_POS)
    vals = [UPS_POS[s] for s in states]
    ax.bar(states, vals, yerr=[UPS_POS_DRIFT] * len(states), color=OK, alpha=0.85,
           capsize=5, width=0.55)
    ax.axhline(0, color="k", lw=1)
    ax.axhspan(-30, 30, color=OK, alpha=0.10)
    ax.set_ylim(-45, 45)
    ax.set_ylabel("Upsilon peak - CMS fit [MeV]")
    ax.set_title("WORKS (1): zero-shot peak positions\nA2frozen stage-3 best, inside +/-30 MeV",
                 color=OK)
    for x, v in zip(states, vals):
        ax.text(x, v + 4, f"{v:+.1f}", ha="center", fontsize=10, fontweight="bold")
    ax.text(0.02, 0.94, "the model never saw Upsilon (mass-blind)",
            transform=ax.transAxes, fontsize=8.5, color=GREY, va="top")

    ax = axes[0, 1]
    x = np.arange(len(UPS_WIDTH))
    ax.bar(x, [UPS_WIDTH[s] for s in UPS_WIDTH], color=BAD, alpha=0.85, width=0.55,
           label="decoded width (native)")
    ax.axhline(UPS_REF, color="k", lw=1.6, label=f"our own fit {UPS_REF:.1f} MeV")
    ax.axhspan(UPS_REF - UPS_REF_ERR, UPS_REF + UPS_REF_ERR, color="k", alpha=0.15)
    ax.axhline(LIT_ALL_ETA[0], color=NEUTRAL, ls="--", lw=1.2,
               label=f"CMS {LIT_ALL_ETA[0]:.0f}+/-{LIT_ALL_ETA[1]:.0f} MeV (all eta)")
    ax.set_xticks(x, list(UPS_WIDTH))
    ax.set_ylabel("decoded Upsilon width [MeV]")
    ax.set_ylim(0, 330)
    ax.set_title("FAILS (1): width off by 2.8-3.4x\nand the failure is located in the mean map",
                 color=BAD)
    ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1, 0]
    names = list(PER_EVENT)
    vals = [PER_EVENT[n] for n in names]
    colors = []
    for n in names:
        colors.append(GREY if n == "identity" else
                      (BAD if n == "upstream OTUS" else (OK if n == "oracle" else NEUTRAL)))
    ax.barh(names, vals, color=colors, alpha=0.85)
    ax.axvline(1.0, color="k", lw=1.4, ls="--")
    ax.text(1.02, -0.42, "identity = doing nothing", fontsize=8, color="k")
    ax.set_xlabel("residual_rms_vs_identity (lower is better)")
    ax.set_xlim(0, 3.6)
    ax.set_title("FAILS (2): per-event inversion ~ identity\n(0.984 vs 1.000; oracle 0.810)",
                 color=BAD)
    for i, v in enumerate(vals):
        ax.text(v + 0.05, i, f"{v:.3f}", va="center", fontsize=8.5)

    ax = axes[1, 1]
    groups = ["68% coverage", "95% coverage"]
    ours = [COV68, COV95]
    null = [COV68_NULL, COV95_NULL]
    x = np.arange(len(groups))
    w = 0.36
    ax.bar(x - w / 2, ours, w, color=BAD, alpha=0.85, label="our encoder")
    ax.bar(x + w / 2, null, w, color=GREY, alpha=0.85, label="finite-draw calibrated null")
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("coverage")
    ax.set_title("FAILS (3): posterior far too narrow\npull 20.40 vs null 1.05", color=BAD)
    ax.legend(fontsize=8)
    for xi, (a, b) in enumerate(zip(ours, null)):
        ax.text(xi - w / 2, a + 0.02, f"{a:.3f}", ha="center", fontsize=8.5)
        ax.text(xi + w / 2, b + 0.02, f"{b:.3f}", ha="center", fontsize=8.5)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, "01_summary_scorecard.png")


def fig02_counterexample() -> None:
    rng = np.random.default_rng(7)
    V = 1.0
    n = 200_000
    z = rng.normal(0.0, 1.0, n)
    eps = rng.normal(0.0, 1.0, n)
    arms = [(1.0, "a = 1.0  (resolution all in the mean map)", NEUTRAL),
            (0.6, "a = 0.6", OK),
            (0.0, "a = 0.0  (resolution all in the noise)", ORANGE)]

    fig = plt.figure(figsize=(12.5, 4.6))
    fig.suptitle(
        "Why it fails: one marginal, two physics\n"
        r"$x = a\,z + \sqrt{V-a^2}\,\varepsilon$,  $z\sim N(0,1)$, "
        r"$\varepsilon\sim N(0,1)$,  $V=1$  --  every $|a|\leq\sqrt{V}$ "
        r"gives the identical $N(0,V)$ marginal",
        fontsize=12, fontweight="bold",
    )

    ax = fig.add_subplot(1, 3, 1)
    xs = np.linspace(-4, 4, 400)
    pdf = np.exp(-xs**2 / (2 * V)) / np.sqrt(2 * np.pi * V)
    for a, label, color in arms:
        x = a * z[:40_000] + np.sqrt(V - a**2) * eps[:40_000]
        ax.hist(x, bins=90, density=True, histtype="step", lw=1.6, color=color,
                label=label.split("  (")[0])
    ax.plot(xs, pdf, "k--", lw=2.0, label="N(0,V) analytic")
    ax.set_xlabel("x")
    ax.set_ylabel("p(x)")
    ax.set_title("(1) the three curves coincide\nnothing is visible in the marginal")
    ax.legend(fontsize=7.5)

    ax = fig.add_subplot(1, 3, 2)
    zg = np.linspace(-2, 2, 9)
    for a, label, color in arms:
        ax.errorbar(zg, a * zg, yerr=np.sqrt(V - a**2), color=color, lw=2, capsize=4,
                    fmt="o", ms=3.5, label=label)
    ax.set_xlabel("z")
    ax.set_ylabel(r"$E[x|z] \pm \sigma$")
    ax.set_title("(2) the conditional structure differs\nslope and noise width trade off")
    ax.legend(fontsize=7.5, loc="upper left")

    ax = fig.add_subplot(1, 3, 3)
    xpos = np.arange(len(arms))
    mean_part = np.array([a**2 for a, _, _ in arms])
    noise_part = np.array([V - a**2 for a, _, _ in arms])
    ax.bar(xpos, mean_part, 0.5, color=NEUTRAL, alpha=0.9, label=r"Var(M(z)) mean map")
    ax.bar(xpos, noise_part, 0.5, bottom=mean_part, color=ORANGE, alpha=0.9,
           label=r"E[$\sigma^2$] noise")
    ax.axhline(V, color="k", ls="--", lw=1.6)
    ax.text(2.45, V + 0.04, "total is conserved = Var(x)", ha="right", fontsize=8.5)
    ax.set_xticks(xpos, ["a=1.0", "a=0.6", "a=0.0"])
    ax.set_ylabel("variance")
    ax.set_ylim(0, 1.35)
    ax.set_title("(3) only the total is conserved\nthe split is free (not identified)")
    ax.legend(fontsize=8, loc="upper center")

    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save(fig, "02_identifiability_counterexample.png")


def fig03_variance_budget() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.suptitle(
        "Law of total variance: Var(x) = Var(M(z)) + E[sigma^2(z)]  (real numbers, MeV)\n"
        "the data fix the total; the prior fixes Var(z); how the two share it is not in the data",
        fontsize=12, fontweight="bold",
    )

    ax = axes[0]
    quad = float(np.hypot(17.6, KERNEL_ONLY_D3B))
    labels = ["CMS data\n(28.03)", "prior\n(14.93)", "D3b mean map\n(17.6)",
              "D3b kernel\n(34.1)", f"quadrature\n({quad:.1f})"]
    vals = [DATA_STD, PRIOR_STD, 17.6, KERNEL_ONLY_D3B, quad]
    colors = [GREY, GREY, NEUTRAL, ORANGE, BAD]
    ax.bar(labels, vals, color=colors, alpha=0.88)
    ax.axhline(DATA_STD, color="k", ls="--", lw=1.5)
    ax.set_ylabel("width [MeV]")
    ax.set_ylim(0, 47)
    ax.set_title(f"(1) the two channels in quadrature = {quad:.1f} MeV = {quad / DATA_STD:.2f}x data\n"
                 "(measured native 38.9 MeV = 1.39x; the excess is the kernel)", color=BAD)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.9, f"{v:.1f}", ha="center", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=7.5)

    ax = axes[1]
    names = list(TARGETS)
    targets = np.array([TARGETS[n] for n in names])
    budget = targets**2 - KERNEL_IMPLIED**2
    ax.bar(names, budget, color=BAD, alpha=0.88)
    ax.axhline(0, color="k", lw=1.4)
    ax.set_ylabel(r"budget $target^2 - kernel^2$  [MeV$^2$]")
    ax.set_title("(2) the budget is negative under all three readings\n"
                 "the kernel already uses it up", color=BAD)
    for i, b in enumerate(budget):
        ax.text(i, b + 35, f"{b:.0f}", ha="center", fontsize=9.5,
                fontweight="bold", color="white")
    ax.tick_params(axis="x", labelsize=8)
    ax.text(0.5, -0.33, "supplied kernel 33.97 MeV = 1.43x the adopted target 23.81 MeV",
            transform=ax.transAxes, ha="center", fontsize=8.5, color=GREY)

    fig.tight_layout(rect=(0, 0, 1, 0.87))
    _save(fig, "03_variance_budget.png")


def fig04_noise_channel() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    fig.suptitle(
        "The noise channel is dead: the resolution is not in the noise, it is in the mean map\n"
        "(Run H audit, forward hooks, 400k events)",
        fontsize=12, fontweight="bold",
    )

    ax = axes[0]
    labels = ["decoded 1S width\n(zero noise)", "of which noise", "CMS reference\n(84.4 MeV)"]
    vals = [UPS_1S_DECODED_STD, NOISE_MOVES, UPS_REF]
    ax.bar(labels, vals, color=[NEUTRAL, BAD, GREY], alpha=0.88)
    ax.set_ylabel("1S width [MeV]")
    ax.set_ylim(0, 320)
    ax.set_title("(1) of 282 MeV only ~15 MeV comes from the noise channel\n"
                 "the 84 MeV resolution was never learned", color=BAD)
    for i, v in enumerate(vals):
        ax.text(i, v + 8, f"{v:.0f}", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(0.97, 0.62, "switch the noise off and the 1S width barely moves\n"
                        "-> the width is baked into the deterministic mean map",
            transform=ax.transAxes, fontsize=8.5, color=GREY, ha="right")

    ax = axes[1]
    stages = ["initialisation", "end of Run H", "physics kernel\n(J/psi kinematics)"]
    core = [6.0e-3, CORE_FLOOR, 8.0e-3]
    tail = [TAIL_INIT, TAIL_FINAL, np.nan]
    x = np.arange(len(stages))
    w = 0.36
    ax.bar(x - w / 2, core, w, color=NEUTRAL, alpha=0.9, label=r"core $\sigma$ (log pT)")
    ax.bar(x + w / 2, [v if np.isfinite(v) else 0 for v in tail], w, color=ORANGE,
           alpha=0.9, label=r"tail $\sigma$ (log pT)")
    ax.axhline(CORE_FLOOR, color="k", ls=":", lw=1.2)
    ax.text(0.02, CORE_FLOOR * 1.2, "core floor 1e-3", fontsize=8,
            transform=ax.get_yaxis_transform(), color="k")
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 3e-2)
    ax.set_xticks(x, stages)
    ax.set_ylabel(r"learned amplitude (log-pT units)")
    ax.set_title("(2) the learned amplitude collapses to the floor\n"
                 "tail: 8.1e-4 -> 1.75e-4 (a factor 4.6)", color=BAD)
    ax.legend(fontsize=8)
    for xi, v in zip(x - w / 2, core):
        ax.text(xi, v * 1.25, f"{v:.1e}", ha="center", fontsize=7.5)
    ax.text(0 + w / 2, TAIL_INIT * 1.3, "8.1e-4", ha="center", fontsize=7.5)
    ax.text(1 + w / 2, TAIL_FINAL * 1.3, "1.75e-4", ha="center", fontsize=7.5)

    fig.tight_layout(rect=(0, 0, 1, 0.86))
    _save(fig, "04_noise_channel_dead.png")


def fig05_refuted() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 4.6))
    ax.axis("off")
    fig.suptitle(
        "Five mechanisms, one failure: each tried to make an unidentifiable split identifiable\n"
        "(each had pre-declared criteria, so each is a falsifiable negative result)",
        fontsize=12, fontweight="bold",
    )
    rows = [[name, crit, meas, verdict] for name, crit, meas, verdict in REFUTED]
    table = ax.table(cellText=rows, colLabels=["mechanism", "pre-declared criterion",
                                               "measured", "verdict"],
                     loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    table.scale(1, 2.5)
    widths = [0.20, 0.26, 0.36, 0.10]
    for (r, c), cell in table.get_celld().items():
        cell.set_width(widths[c])
        cell.set_edgecolor("#cccccc")
        if r == 0:
            cell.set_facecolor("#2f3b52")
            cell.set_text_props(color="white", fontweight="bold")
        elif c == 3:
            cell.set_facecolor("#f6d5d2")
            cell.set_text_props(color=BAD, fontweight="bold", ha="center")
        elif r % 2 == 0:
            cell.set_facecolor("#f7f7f7")
    ax.text(
        0.5, 0.02,
        "common cause (I3): every unpaired marginal objective is invariant under the "
        r"measure-preserving re-mixing $(M,\,p_\varepsilon)\to(M\circ T,\,p_\varepsilon\circ T)$, "
        r"$T_\#\sigma=\sigma$",
        transform=ax.transAxes, ha="center", fontsize=9.5, color=NEUTRAL,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.90))
    _save(fig, "05_refuted_mechanisms.png")


def fig06_ood_pt() -> None:
    path = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/upsilon_map_spread/upsilon_map_spread.json"
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)

    state = payload["states"]["upsilon1s"]
    bins = state["pt_bins"]
    centers = [0.5 * (b["pair_pt_low_gev"] + b["pair_pt_high_gev"]) for b in bins]
    stds = [b["residual_std_mev"] for b in bins]
    means = [b["residual_mean_mev"] for b in bins]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    fig.suptitle(
        "The OOD width failure is a pair-pT extrapolation artefact (I6, real artifact)\n"
        f"checkpoint {Path(payload['checkpoint']).name}, zero noise, "
        f"1S {state['sampled']:,} events in {len(bins)} pair-pT quantiles",
        fontsize=12, fontweight="bold",
    )

    ax = axes[0]
    ax.plot(centers, stds, "o-", color=BAD, lw=2, ms=6)
    ax.set_xscale("log")
    ax.set_xlabel("pair-pT [GeV]")
    ax.set_ylabel("residual std [MeV]")
    ax.set_title("(1) healthy at low pT, collapsing at high pT")
    for xi, yi in zip(centers, stds):
        ax.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)
    ax.set_ylim(0, max(stds) * 1.25)

    ax = axes[1]
    ax.plot(centers, means, "s-", color=NEUTRAL, lw=2, ms=6)
    ax.axhline(0, color="k", lw=1.2, ls="--")
    ax.set_xscale("log")
    ax.set_xlabel("pair-pT [GeV]")
    ax.set_ylabel("residual mean [MeV]")
    ax.set_title("(2) the bias changes sign near 4 GeV\n(+89 -> -164 MeV)")
    for xi, yi in zip(centers, means):
        ax.annotate(f"{yi:+.0f}", (xi, yi), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=8)

    ax = axes[2]
    names = list(MEDIAN_MUON_PT)
    pts = [MEDIAN_MUON_PT[n] for n in names]
    ax.scatter(pts, [0, 0, 0], s=180, color=[OK, OK, BAD], zorder=3)
    ax.set_xscale("log")
    ax.set_yticks([])
    ax.set_ylim(-1, 1)
    ax.set_xlabel("median muon pT in the region [GeV]")
    for xi, n in zip(pts, names):
        ax.annotate(n, (xi, 0), textcoords="offset points", xytext=(0, 16),
                    ha="center", fontsize=9.5, fontweight="bold")
    ax.axvspan(11, 45, color=OK, alpha=0.10)
    ax.text(22, -0.55, "training range\n(J/psi, Z)", ha="center", fontsize=8.5, color=OK)
    ax.annotate("", xy=(4.67, -0.25), xytext=(11, -0.25),
                arrowprops=dict(arrowstyle="->", color=BAD, lw=1.8))
    ax.text(6.2, -0.42, "the model must extrapolate down", fontsize=8.5, color=BAD,
            ha="center")
    ax.set_title("(3) why extrapolation is unavoidable: Upsilon sits outside")

    fig.tight_layout(rect=(0, 0, 1, 0.87))
    _save(fig, "06_ood_pt_extrapolation.png")


def fig07_kernel() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    fig.suptitle(
        "Kernel calibration: one pT law hits both training regions (works), "
        "the estimator convention is not aligned (partly fails)",
        fontsize=12, fontweight="bold",
    )

    ax = axes[0]
    x = np.arange(len(KERNEL_RATIO))
    w = 0.34
    ax.bar(x - w / 2, [KERNEL_RATIO[k]["J/psi"] for k in KERNEL_RATIO], w,
           color=OK, alpha=0.9, label="J/psi")
    ax.bar(x + w / 2, [KERNEL_RATIO[k]["Z"] for k in KERNEL_RATIO], w,
           color=NEUTRAL, alpha=0.9, label="Z")
    ax.axhline(1.0, color="k", lw=1.5)
    ax.axhspan(0.95, 1.05, color="k", alpha=0.08)
    for i, k in enumerate(KERNEL_RATIO):
        for off, key in ((-w / 2, "J/psi"), (w / 2, "Z")):
            v = KERNEL_RATIO[k][key]
            ax.text(i + off, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, list(KERNEL_RATIO))
    ax.set_ylim(0.94, 1.05)
    ax.set_ylabel("fitted / target")
    ax.set_title("(1) knee 20 GeV: both regions hit at once\n(J/psi and Z within 1.00 +/- 0.02)")
    ax.legend(fontsize=8, ncol=2)

    ax = axes[1]
    labels = ["kernel std", "kernel robust", "data std", "data robust"]
    vals = [KERNEL_STD, KERNEL_ROBUST, DATA_STD_JPSI, DATA_ROBUST_JPSI]
    ax.bar(labels, vals, color=[BAD, BAD, NEUTRAL, NEUTRAL], alpha=0.88)
    ax.set_ylabel("J/psi width [MeV]")
    ax.set_ylim(0, 48)
    ax.set_title("(2) kernel std > robust, data std < robust\n"
                 "=> calibrating on robust overshoots the std by ~19%", color=BAD)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.9, f"{v:.1f}", ha="center", fontsize=9)
    ax.text(0.98, 0.97,
            f"shipped kernel: std {KERNEL_STD_SHIPPED:.1f} / robust {KERNEL_ROBUST_SHIPPED:.1f}\n"
            f"Upsilon(1S) prediction (unseen): std E {UPS_PRED['std E']:.3f}x / "
            f"std A {UPS_PRED['std A']:.3f}x",
            transform=ax.transAxes, fontsize=8.2, color=GREY, va="top", ha="right")
    ax.tick_params(axis="x", labelsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.88))
    _save(fig, "07_kernel_calibration.png")


def _box(ax, x, y, w, h, text, color, fontsize=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                linewidth=1.3, edgecolor=color, facecolor=color + "1f"))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            fontweight="bold" if bold else "normal")


def fig08_decision_tree() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.suptitle("What is running now, and what decides the next step (2026-10-06)",
                 fontsize=12.5, fontweight="bold")

    _box(ax, 0.02, 0.80, 0.30, 0.13,
         "HPC3 four-arm grid (the only live run)\n"
         "kneeStd / kneeStdA /\nkneeStdTail10 / kneeStdTail00", NEUTRAL, 8.8)
    _box(ax, 0.36, 0.81, 0.24, 0.11,
         "prediction: decoded std\n30-36 MeV (now 1.42x)", GREY, 8.6)
    _box(ax, 0.63, 0.80, 0.35, 0.13,
         "pre-declared kill:\nwithin-z at target but decoded std\nwill not fall below ~36 MeV",
         ORANGE, 8.6)

    for start, end in (((0.32, 0.865), (0.36, 0.865)), ((0.60, 0.865), (0.63, 0.865))):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                     color="#444444"))
    ax.add_patch(FancyArrowPatch((0.805, 0.80), (0.805, 0.752), arrowstyle="-|>",
                                 mutation_scale=14, color="#444444"))
    _box(ax, 0.645, 0.665, 0.32, 0.08, "readout (wait for it)", "#444444", 8.6)

    _box(ax, 0.03, 0.44, 0.42, 0.14,
         "Branch A (kill fires)\nthe estimator was never binding => the residual is the "
         "mean map's ~20 MeV\n-> P3 redesign: a pT-resolved mean-map constraint (I6 targets)",
         BAD, 8.6)
    _box(ax, 0.55, 0.44, 0.42, 0.14,
         "Branch B (tail axis succeeds)\nkernel shape settled => attention moves to the same "
         "mean-map residual\n-> same downstream, but the kernel is cleared",
         OK, 8.6)
    ax.add_patch(FancyArrowPatch((0.70, 0.665), (0.42, 0.585), arrowstyle="-|>",
                                 mutation_scale=14, color=BAD))
    ax.add_patch(FancyArrowPatch((0.86, 0.665), (0.80, 0.585), arrowstyle="-|>",
                                 mutation_scale=14, color=OK))

    _box(ax, 0.03, 0.20, 0.29, 0.17,
         "In parallel: get paired data\n(1) ppzee 331,699 + 160,000 pairs (now)\n"
         "(2) CMS record 12353 -> Z->mumu pilot\n(3) Delphes low-mass + fixed-truth replay",
         NEUTRAL, 8.4)
    _box(ax, 0.36, 0.20, 0.28, 0.17,
         "In parallel: write the paper (now)\nnarrow theorem + falsifiable counterexample\n"
         "five refuted mechanisms + measurements\npositive results upgrade the claims",
         OK, 8.4)
    _box(ax, 0.68, 0.20, 0.29, 0.17,
         "In parallel: fix the hard defects\n84 MeV provenance (our own fit)\n"
         "the FSR argument does not hold\nDelphes default card is unusable",
         ORANGE, 8.4)

    _box(ax, 0.02, 0.03, 0.95, 0.11,
         "Strategic filter: every new experiment must supply an external ingredient "
         "(paired data / published calibration / a supplied kernel)\n"
         "or impose a structural constraint (freezing / capacity / component structure). "
         "Transformer swaps, deeper flows, more loss tuning: excluded by the evidence.",
         "#2f3b52", 8.4, bold=True)

    fig.tight_layout()
    _save(fig, "08_decision_tree.png")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig01_summary()
    fig02_counterexample()
    fig03_variance_budget()
    fig04_noise_channel()
    fig05_refuted()
    fig06_ood_pt()
    fig07_kernel()
    fig08_decision_tree()


if __name__ == "__main__":
    main()
