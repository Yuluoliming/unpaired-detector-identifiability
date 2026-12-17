
from pathlib import Path
p=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth\code\ml\analytic_jacobian.py")
lines=p.read_text(encoding="utf-8").splitlines()
for lo,hi in [(250,300),(470,505),(520,560)]:
    print("====",lo,hi)
    for i in range(lo-1,hi):
        print(f"{i+1}: {lines[i]}")
