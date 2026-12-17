
from pathlib import Path
t=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\paper\main.tex").read_text(encoding="utf-8").splitlines()
for pat in ["196","438","2537","13.9","75.4","0.36","1.40","8.18","30/36","21/36"]:
    print("=== ",pat)
    n=0
    for i,l in enumerate(t,1):
        if pat in l:
            print(i, l.strip()[:260]); n+=1
    print("count",n)
