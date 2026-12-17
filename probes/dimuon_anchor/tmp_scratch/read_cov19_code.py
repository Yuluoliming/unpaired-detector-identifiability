
from pathlib import Path
p=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\code\ml\seed40_covariance_19cell.py")
lines=p.read_text(encoding="utf-8").splitlines()
for i in range(0,min(80,len(lines))):
    print(f"{i+1}: {lines[i]}")
