from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")

fig12 = '''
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
        ("marginal_identity", "marginal\\nidentity mean", "#999999"),
        ("marginal_learned", "marginal\\nlearned mean", "#4c72b0"),
        ("pairs_only_identity", "pairs only\\nidentity mean", "#8ca6cf"),
        ("marginal+pairs_identity", "marginal+pairs\\nidentity mean", "#55a868"),
        ("marginal+pairs_learned", "marginal+pairs\\nlearned mean", "#c44e52"),
        ("marginal+pairs_shuffled", "marginal+pairs\\nshuffled control", "#8172b2"),
    ]
    names = list(samples.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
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
                 color=colour, label=label.replace("\\n", " "))
    for name_index, name in enumerate(names):
        for arm_index, (key, _label, _colour) in enumerate(arms):
            entry = (samples[name].get("arms") or {}).get(key) or {}
            per_seed = entry.get("width_pooled_std_z_per_seed") or []
            x = name_index + (arm_index - (len(arms) - 1) / 2) * width
            axis.scatter([x] * len(per_seed), per_seed, s=8, color="k", zorder=3)
    axis.set_xticks(positions)
    axis.set_xticklabels([PRETTY.get(name, name) for name in names], fontsize=8)
    axis.set_ylabel("conditional width (pooled z-std); dots = seeds")
    axis.set_ylim(0.0, 1.5)
    axis.set_title("A. pairs restore the width; the trained trunk needs the mean term")
    axis.legend(fontsize=6, ncol=2)

    axis = axes[1]
    for index, (key, label, colour) in enumerate(arms):
        values = []
        for name in names:
            entry = (samples[name].get("arms") or {}).get(key) or {}
            values.append(max(entry.get("mean_map_activity_std_mean", np.nan), 1e-8))
        axis.bar(positions + (index - (len(arms) - 1) / 2) * width, values, width=width,
                 color=colour)
    card_mean = np.nanmedian([samples[name].get("card_rms_sigma_init", np.nan) ** 2 / 2
                              for name in names])
    axis.axhline(card_mean, color="k", ls=":", lw=1.2,
                 label=f"card-law true mean shift ~{card_mean:.1e}")
    axis.set_yscale("log")
    axis.set_xticks(positions)
    axis.set_xticklabels([PRETTY.get(name, name) for name in names], fontsize=8)
    axis.set_ylabel("mean-map activity (std of mu) (log)")
    axis.set_title("B. the trunk absorbs the marginal only when pairs are absent")
    axis.legend(fontsize=7)
    fig.suptitle("H2: paired information restores the OTUS decoder trunk (artifact-measured; Delphes, not CMS)",
                 fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig13_learned_decoder.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")

'''
anchor = "def main() -> int:"
assert "figure_task_headroom" not in t
t = t.replace(anchor, fig12 + anchor)
t = t.replace("    figure_structured_shape_scan()\n    return 0",
              "    figure_structured_shape_scan()\n    figure_task_headroom()\n    figure_learned_decoder()\n    return 0")
p.write_text(t, encoding="utf-8")
print("fig12/fig13 added")
