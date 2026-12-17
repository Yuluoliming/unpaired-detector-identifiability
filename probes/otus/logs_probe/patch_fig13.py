from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
start = t.index("def figure_learned_decoder() -> None:")
end = t.index("def main() -> int:")
new = '''def figure_learned_decoder() -> None:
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


'''
t = t[:start] + new + t[end:]
p.write_text(t, encoding="utf-8")
print("fig13 improved")
