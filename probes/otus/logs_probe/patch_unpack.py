from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/tier1_law_fit.py")
t = p.read_text(encoding="utf-8")
t = t.replace('        widths_new, _ = current_widths(result["params"])',
              '        widths_new, windowed_new, _ = current_widths(result["params"])')
# also the initial calls are already 3-tuple; verify no other 2-tuple use
p.write_text(t, encoding="utf-8")
import re
print([m.group(0) for m in re.finditer(r"= current_widths\(", t)])
