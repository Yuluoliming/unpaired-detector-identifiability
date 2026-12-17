from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
fig11 = '''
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
        labels.append(f"{name.replace('_', ' ')}\\n({block['n_numbers']} number"
                      f"{'s' if block['n_numbers'] > 1 else ''})")
        worst.append(100 * verified["worst"])
        jpsi.append(100 * verified["jpsi"])
        z.append(100 * verified["z"])
        one_s.append(100 * verified["upsilon1s"])
    for name, block in free.items():
        verified = block["verified_deviation"]
        labels.append(f"{name.replace('_', ' ')}\\n(in-domain fit)")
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

'''
anchor = "def main() -> int:"
assert "figure_structured_shape_scan" not in t
t = t.replace(anchor, fig11 + anchor)
t = t.replace("    figure_structured_width_ladder()\n    return 0",
              "    figure_structured_width_ladder()\n    figure_structured_shape_scan()\n    return 0")
p.write_text(t, encoding="utf-8")
print("fig11 added")
