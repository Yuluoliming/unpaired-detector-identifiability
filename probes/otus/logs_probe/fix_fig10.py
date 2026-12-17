from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")

# ---- fix panel C and D and titles in figure_structured_width_ladder
old_start = t.index("    axis = axes[1][0]\n    labels = []")
old_end = t.index("    fig.suptitle(\"(a) feasibility of a self-consistent width target")
new_body = '''    axis = axes[1][0]
    std_implied = (implied or {}).get("std_convention") or {}
    robust_implied = (implied or {}).get("robust_convention") or {}
    labels: list[str] = []
    values: list[float] = []
    colours: list[str] = []
    for region in ("jpsi", "z"):
        if region in std_implied:
            labels.append(f"{region}\\nmean-std")
            values.append(std_implied[region])
            colours.append("#4c72b0" if region == "jpsi" else "#c44e52")
        if region in robust_implied:
            labels.append(f"{region}\\nrobust")
            values.append(robust_implied[region])
            colours.append("#8ca6cf" if region == "jpsi" else "#e08a8c")
    if upsilon:
        labels.append("Upsilon\\n1S (held out)")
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
    axis.set_title("C. the scale each estimator/target implies:\\nmean-std agrees, robust and 1S do not")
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
    axis.set_title("D. the CMS marginal does not identify the scale\\n(the W1 minimum is biased by shape differences)")
    axis.legend(fontsize=7)

'''
t = t[:old_start] + new_body + t[old_end:]
t = t.replace('    axes[0][0].set_ylabel("delivered within-z std / required")',
              '    axes[0][0].set_ylabel("delivered mean within-z std / required")')
t = t.replace('    axis.set_ylabel("delivered within-z std / required")',
              '    axis.set_ylabel("delivered mean within-z std / required")')
t = t.replace('A. delivered width is linear in the scale;\\nstd convention is satisfied by one scale',
              'A. width is exactly linear in the scale (mean-std estimator)')
p.write_text(t, encoding="utf-8")
print("fig10 panels C/D fixed")
