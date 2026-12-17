
from pathlib import Path
p=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\paper\main.tex")
lines=p.read_text(encoding="utf-8").splitlines()
for lo,hi,tag in [(280,320,"Fisher"),(350,380,"selection"),(20,45,"abstract")]:
    print("====",tag)
    for i in range(lo-1,hi):
        print(f"{i+1}: {lines[i]}")
