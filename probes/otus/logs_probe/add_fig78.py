from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
fig78 = '''
def figure_structscale() -> None:
    data = load("structscale")
    if data is None:
        return
    read = data["read"]
    rows = []
    for label, key in (
        ("marginal only\\n(1 scale, trained)", "read1_marginal_s_collapse"),
        ("+ paired NLL\\n(N=1000)", "read2_paired_band_every_seed"),
        ("+ delivered-width\\nanchor (no pairs)", "read3_anchor_band_every_seed"),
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
            s_text = "\\ns=" + "/".join(f"{float(v):.3f}" for v in s_values.values())
        axis.annotate(f"{value:.3f}{s_text}", (index, value), xytext=(0, 5),
                      textcoords="offset points", ha="center", fontsize=7)
    axis.set_xticks(positions)
    axis.set_xticklabels([r[0] for r in rows], fontsize=8)
    axis.set_ylabel("pooled conditional width ratio (measured / declared card)")
    axis.set_ylim(0.0, 1.18)
    axis.set_title("A1: frozen shape + ONE scale is held at the declared calibration by a "
                   "1-parameter anchor (no pairs)")
    axis.legend(fontsize=8, loc="upper left")
    fig.suptitle("Known-K bench, structured-scale probe (artifact-measured, Delphes not CMS)",
                 fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig7_structured_scale.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def figure_cms_unfolding() -> None:
    data = load("unfolding_cms")
    if data is None:
        return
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
        axis.stairs(truth_hist, edges, label="truth prior", color="#4c72b0")
        axis.stairs(data_hist, edges, label="CMS data (identity)", color="#999999")
        axis.stairs(decoded_hist, edges, label="model D(z)", color="#8172b2", alpha=0.7)
        axis.plot(centres, unfolded, label="Richardson-Lucy unfolded", color="#c44e52", lw=1.6)
        axis.set_xlabel("dimuon mass [GeV]")
        axis.set_ylabel("normalised density per bin")
        axis.set_yscale("log")
        axis.legend(fontsize=7)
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

'''
anchor = "def main() -> int:"
assert "figure_structscale" not in t
t = t.replace(anchor, fig78 + anchor)
t = t.replace("    figure_width_recipe()\n    return 0",
              "    figure_width_recipe()\n    figure_structscale()\n    figure_cms_unfolding()\n    return 0")
p.write_text(t, encoding="utf-8")
print("fig7/fig8 added")
