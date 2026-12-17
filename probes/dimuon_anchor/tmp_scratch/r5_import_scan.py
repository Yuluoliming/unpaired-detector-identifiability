import re
from pathlib import Path
md = (Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/release/minimal_code_set.md")).read_text(encoding="utf-8")
bt = chr(96)
paths = []
for line in md.splitlines():
    if line.startswith("|") and "code/" in line:
        parts = line.split(bt)
        if len(parts) >= 3 and parts[1].startswith("code/"):
            if parts[1] not in paths: paths.append(parts[1])
print("n_paths", len(paths))
imports = {}
for p in paths:
    f = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor")/p
    if not f.exists(): print("MISSING", p); continue
    txt = f.read_text(encoding="utf-8", errors="replace")
    lines = [l.strip() for l in txt.splitlines() if re.match(r"\s*(from|import)\s", l)]
    imports[p] = lines
for p, lines in imports.items():
    print("")
    print("##", p)
    for e in lines: print("   ", e)