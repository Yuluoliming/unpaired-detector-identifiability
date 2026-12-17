
from pathlib import Path
p=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\paper\main.tex")
lines=p.read_text(encoding="utf-8").splitlines()
for i in range(548,596):
    print(f"{i+1}: {lines[i]}")
