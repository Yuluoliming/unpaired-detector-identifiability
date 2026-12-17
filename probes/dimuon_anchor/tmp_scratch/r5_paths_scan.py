import re
from pathlib import Path
md = (Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/release/minimal_code_set.md")).read_text(encoding="utf-8")
bt = chr(96)
paths = []
for line in md.splitlines():
    if line.startswith("|") and "code/" in line:
        parts = line.split(bt)
        if len(parts) >= 3 and parts[1].startswith("code/") and parts[1] not in paths: paths.append(parts[1])
pat = re.compile(r"ROOT|DSET|HISTS|OUT|__file__|parents\[|sys\.path|Path\(__file__\)|work/|results/")
for rel in paths:
    txt = (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor")/rel).read_text(encoding="utf-8", errors="replace").splitlines()
    hits=[]
    for i,l in enumerate(txt,1):
        s=l.strip()
        if pat.search(s) and not s.startswith("#") and not s.startswith("Run:") and len(s)<170:
            hits.append(f"{i}: {s}")
    if hits:
        print("\n## "+rel)
        for h in hits: print("   "+h)