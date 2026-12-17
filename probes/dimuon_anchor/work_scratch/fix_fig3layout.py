import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''    ax.legend(fontsize=8.5, loc="lower left", ncol=1, framealpha=0.9)
    ax.text(0.985, 0.03,
            "training set = $J/\\\\psi$ only (the $Z$ contributes no usable bin); "
            "held-out regions blocked by enforce_hygiene()",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8,
            style="italic", color=C["muted"])'''
new = '''    ax.legend(fontsize=8.0, loc="lower left", ncol=2, framealpha=0.95,
              borderpad=0.4, handletextpad=0.5, columnspacing=1.2)
    # put the method note OUTSIDE the axes so it cannot collide with the legend
    fig.subplots_adjust(bottom=0.26)
    fig.text(0.5, 0.035,
             "training set = $J/\\\\psi$ only (the $Z$ contributes no usable bin); "
             "held-out regions blocked by enforce_hygiene()",
             ha="center", va="bottom", fontsize=8, style="italic", color=C["muted"])'''
assert old in s, "layout block not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("layout fixed: note moved outside the axes, legend in two columns")
