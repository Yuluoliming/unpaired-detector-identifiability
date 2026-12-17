from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
fig6 = '''
def figure_width_recipe() -> None:
    staged = load("staged_calibration")
    q5 = load("forward_budget")
    if staged is None or q5 is None:
        return
    rows = []
    marginal = q5.get("read", {}).get("marginal_only_width_ratio_mean")
    if marginal is not None:
        rows.append(("marginal only\\n(0 pairs)", float(marginal), None, None))
    joint = q5.get("read", {}).get("full_pairing_width_ratio_mean")
    if joint is not None:
        rows.append(("joint\\n(Q5, N=all)", float(joint), 0.881, 0.950))
    freeze = staged["staged"]["staged_freeze"]["all"]
    rows.append(("staged freeze\\n(w=0, N=all)", freeze["width_ratio_mean"],
                 freeze["width_ratio_min"], freeze["width_ratio_max"]))
    collapsed = staged["mechanism_diagnosis"]["arms"]["collapsed_paired_only_lr1e-3"]["all"]
    rows.append(("collapsed optimum\\n+ paired, lr 1e-3", collapsed["width_ratio_mean"],
                 collapsed["width_ratio_min"], collapsed["width_ratio_max"]))
    reset_joint = staged["mechanism_diagnosis"]["arms"]["reset_joint"]["all"]
    rows.append(("RESET + full objective\\n+ paired (N=all)", reset_joint["width_ratio_mean"],
                 reset_joint["width_ratio_min"], reset_joint["width_ratio_max"]))
    reset_pair = staged["mechanism_diagnosis"]["arms"]["reset_paired_only"]["all"]
    rows.append(("reset + paired only\\n(N=all)", reset_pair["width_ratio_mean"],
                 reset_pair["width_ratio_min"], reset_pair["width_ratio_max"]))
    supervised = q5.get("read", {}).get("supervised_width_ratio_mean")
    if supervised is not None:
        rows.append(("supervised only\\n(reference)", float(supervised), 1.040, 1.054))
    fig, axis = plt.subplots(figsize=(10.0, 4.2))
    axis.axhspan(0.9, 1.1, color="#55a868", alpha=0.15, label="pre-declared band [0.9, 1.1]")
    axis.axhline(1.0, ls="--", color="k", lw=1.0)
    positions = np.arange(len(rows))
    values = [r[1] for r in rows]
    colours = ["#c44e52" if (v < 0.9 or v > 1.1) else "#4c72b0" for v in values]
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

'''
anchor = "def main() -> int:"
assert anchor in t and "figure_width_recipe" not in t
t = t.replace(anchor, fig6 + anchor)
t = t.replace("    figure_diagnostic_power()\n    return 0",
              "    figure_diagnostic_power()\n    figure_width_recipe()\n    return 0")
p.write_text(t, encoding="utf-8")
print("fig6 added")
