from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
fig10 = '''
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
    axis.set_ylabel("delivered within-z std / required")
    axis.set_title("A. delivered width is linear in the scale;\\nstd convention is satisfied by one scale")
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
    labels = []
    values = []
    for region in ("jpsi", "z"):
        if region in implied:
            labels.append(f"{region}\\n(std)")
            values.append(implied["std_convention"][region])
            labels.append(f"{region}\\n(robust)")
            values.append(implied["robust_convention"][region])
    if upsilon:
        labels.append("Upsilon 1S")
        values.append((data.get("upsilon_1s_held_out") or {}).get("implied_scale_1S_target"))
    positions = np.arange(len(labels))
    axis.bar(positions, values, width=0.6, color=["#4c72b0", "#4c72b0", "#c44e52", "#c44e52", "#8172b2"][:len(labels)])
    best_std = (best.get("std_convention") or {}).get("scale")
    if best_std:
        axis.axhline(best_std, color="#55a868", ls="--", lw=1.2,
                     label=f"in-domain compromise {best_std:.3f}")
    axis.set_xticks(positions)
    axis.set_xticklabels(labels, fontsize=7)
    axis.set_ylabel("scale implied by the target")
    axis.set_title("C. the scale each target implies")
    axis.legend(fontsize=7)

    axis = axes[1][1]
    identity = {}
    for region in ("jpsi", "z"):
        if region not in rows:
            continue
        scales = [row["scale"] for row in rows[region]]
        values = [row.get("marginal_w1_gev", np.nan) for row in rows[region]]
        floor = (data.get("data_driven_scale_from_cms_marginal") or {}).get(region, {})
        identity[region] = floor
        axis.plot(scales, values, marker="o", ms=3, color=colours[region],
                  label=f"{PRETTY[region]} marginal W1")
    axis.set_xlabel("structured amplitude scale")
    axis.set_ylabel("W1(decoded marginal, CMS x) [GeV]")
    axis.set_title("D. the CMS marginal W1 is a biased scale estimator\\n(shape differences dominate)")
    axis.legend(fontsize=7)

    fig.suptitle("(a) feasibility of a self-consistent width target on the CMS structured response "
                 "(artifact-measured; Upsilon held out)", fontsize=10)
    fig.tight_layout()
    out = FIG_DIR / "fig10_structured_width_ladder.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")

'''
anchor = "def main() -> int:"
assert "figure_structured_width_ladder" not in t
t = t.replace(anchor, fig10 + anchor)
t = t.replace("    figure_run_j()\n    return 0",
              "    figure_run_j()\n    figure_structured_width_ladder()\n    return 0")
p.write_text(t, encoding="utf-8")
print("fig10 added")
