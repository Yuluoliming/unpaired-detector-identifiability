
from pathlib import Path
t=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\paper\main.tex").read_text(encoding="utf-8").splitlines()
for pat in ["16 cells","20 cells","16x16","19 usable","covariance"]:
    print("=== ",pat)
    for i,l in enumerate(t,1):
        if pat in l: print(i,l.strip()[:240])
