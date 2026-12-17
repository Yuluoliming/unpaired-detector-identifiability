from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
fig9 = '''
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
    axes[0].set_title("The marginal objective drags the single scale;\\nthe anchor resists, the surrogate pulls to ~1.0")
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
        axes[1].set_title("Delivered width: no trained arm reaches the\\nfrozen declared calibration (0.995-1.007)")
        axes[1].legend(fontsize=7, loc="lower left")
    fig.suptitle("Run J: structured response channel on CMS open data (artifact-measured)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig9_run_j.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")

'''
anchor = "def main() -> int:"
assert "figure_run_j" not in t
t = t.replace(anchor, fig9 + anchor)
t = t.replace("    figure_cms_unfolding()\n    return 0",
              "    figure_cms_unfolding()\n    figure_run_j()\n    return 0")
p.write_text(t, encoding="utf-8")
print("fig9 added")
