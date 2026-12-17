
from pathlib import Path
p=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\docs\CURRENT_VALUES.md")
lines=p.read_text(encoding="utf-8").splitlines()
for i in range(0,52):
    print(f"{i+1}: {lines[i]}")
