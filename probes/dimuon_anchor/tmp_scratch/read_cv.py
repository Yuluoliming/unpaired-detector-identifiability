
from pathlib import Path
p=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\docs\CURRENT_VALUES.md")
print("LINES",len(p.read_text(encoding="utf-8").splitlines()))
lines=p.read_text(encoding="utf-8").splitlines()
for i,l in enumerate(lines):
    if any(k in l for k in ["seed","covariance","closure","4.3","89","16 ","19 ","40--200","40–200"]):
        print(f"{i+1}: {l}")
