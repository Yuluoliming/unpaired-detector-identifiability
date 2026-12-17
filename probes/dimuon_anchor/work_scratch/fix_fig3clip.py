import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''        ax.annotate(f"{npass}/{ratios.size}\\nmedian {med:.3f}",
                    xy=(xs.mean(), max(ratios.max(), 1 + tol) + 0.035),'''
new = '''        # clamp inside the axes: the Upsilon points reach 1.24 and would push the
        # label above ylim=1.30 where it is clipped
        ypos = min(max(ratios.max(), 1 + tol) + 0.035, 1.24)
        ax.annotate(f"{npass}/{ratios.size}\\nmedian {med:.3f}",
                    xy=(xs.mean(), ypos),'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("annotation clamped")
