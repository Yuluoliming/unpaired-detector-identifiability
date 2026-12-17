import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    ax.set_xticks(ticks)', '    ax.grid(False)   # reference style: no grid on comparison figures\n    ax.set_xticks(ticks)')
p.write_text(s, encoding="utf-8", newline="\n")
print("grid off")
