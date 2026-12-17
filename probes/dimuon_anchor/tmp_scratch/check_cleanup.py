
from pathlib import Path
R=Path(r"C:\Users\AhrixMarin\Desktop\otus_rebirth")
names=["main.aux","main.log","main.out","build1.log","build2.log","tmp_pass1.log","tmp_pass2.log",".\\Python","Python"]
for n in names:
    hits=[]
    for p in list((R/"docs").rglob("*.md"))+list((R/"deliverables").rglob("*.md")):
        t=p.read_text(encoding="utf-8",errors="ignore")
        if n in t: hits.append(str(p.relative_to(R)))
    print(n,"->",hits[:8])
print("tmp dirs:")
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/r3fix","C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/tmp_copies/r3pkg"]:
    q=R/p
    print(p,q.exists(),sum(1 for _ in q.rglob("*")) if q.exists() else 0)
print("Python dir exists", (R/"Python").exists())
if (R/"Python").exists():
    import os
    print("Python sz", sum(f.stat().st_size for f in (R/"Python").rglob("*") if f.is_file())/1e6)
