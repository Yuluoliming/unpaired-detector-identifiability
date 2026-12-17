import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = p.read_text(encoding="utf-8")
old_start = s.index("    axz = fig.axes[1 + 2 * (len(REGIONS) - 1)]")
old_end = s.index('    out = OUT / "mass_response_three_regions.png"')
new = '''    axz = fig.axes[1 + 2 * (len(REGIONS) - 1)]
    axz.clear()
    axz.set_yticks([]); axz.set_xticks([])
    axz.set_xlabel("")
    axz.text(0.5, 0.62, "no ratio panel", transform=axz.transAxes,
             ha="center", va="center", fontsize=9, weight="bold", clip_on=True)
    axz.text(0.5, 0.30,
             "$S/B=0.03$ at $\\\\pm1\\\\sigma$\\n"
             "signal and background\\n"
             "cannot be separated, so a\\n"
             "sim/data ratio measures the fit",
             transform=axz.transAxes, ha="center", va="center",
             fontsize=7.0, style="italic", color=C["muted"],
             linespacing=1.35, clip_on=True)
'''
s = s[:old_start] + new + s[old_end:]
p.write_text(s, encoding="utf-8", newline="\n")
print("annotation now anchored to the Z axes")
