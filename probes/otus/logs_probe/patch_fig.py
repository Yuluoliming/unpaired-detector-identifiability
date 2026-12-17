from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
t = t.replace('    axes[0].legend(fontsize=8, loc="upper right")',
              '    axes[0].set_ylim(0.0, 0.040)\n    axes[0].legend(fontsize=7, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), borderaxespad=0.0)')
t = t.replace('    axes[0].set_title("Per-event inversion is at its ceiling")',
              '    axes[0].set_title("Per-event inversion is at its ceiling", pad=18)')
p.write_text(t, encoding="utf-8")
print("patched")
