from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/structured_width_ladder.py")
t = p.read_text(encoding="utf-8")
import re
start = t.index("    upsilon_summary = {}")
end = t.index("    payload = {")
print(t[start:end])
