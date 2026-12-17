
import hashlib, os, sys
from pathlib import Path

old = b"otus_rebirth"
new = b"dimuon_anchor"

exclude = {
    "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/DIMUON_ANCHOR_RENAME_AND_RELEASE_FOR_DEEPSEEK_2026-11-05.md",
    "C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/RELEASE_STATUS_2026-11-05.md",
}

targets = []
docs = sorted((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\docs")).rglob("*.md"))
for p in docs:
    rel = p.as_posix()
    if rel in exclude:
        continue
    targets.append(("workspace", p, rel))

fastsim = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs")
if fastsim.is_dir():
    for p in sorted(fastsim.rglob("*.md")):
        targets.append(("fastsim", p, str(p)))

rows = []
for area, p, label in targets:
    data = p.read_bytes()
    n = data.count(old)
    if n == 0:
        continue
    bak = p.with_name(p.name + ".bak_r4")
    if not bak.exists():
        bak.write_bytes(data)
    p.write_bytes(data.replace(old, new))
    after = p.read_bytes()
    rows.append((area, label, n, after.count(old), hashlib.sha256(after).hexdigest()[:16]))

print("area,file,replaced,remaining,sha16")
for r in rows:
    print(",".join(str(x) for x in r))
print("total_files_modified", len(rows))
print("total_occurrences", sum(r[2] for r in rows))
