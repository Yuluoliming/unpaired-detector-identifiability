import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_anchor_scaling.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''    note = ("four parameters; the best 4-cell subset already\\n"
            "reaches 5x the 20-cell result, while the median\\n"
            "4-cell subset is two orders worse")
    ax.text(0.03, 0.06, note, transform=ax.transAxes, fontsize=7.5,
            style="italic", color=C["muted"], va="bottom")'''
new = '''    ax.set_ylim(1.1e-4, 4.0)
    note = (f"{d['n_params']} parameters; where the cells are matters more\\n"
            f"than how many: the best 4-cell subset is within 1.6x of the\\n"
            f"{d['n_cells']}-cell result")
    ax.text(0.03, 0.03, note, transform=ax.transAxes, fontsize=7.5,
            style="italic", color=C["muted"], va="bottom")'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("note repositioned, ylim padded")
