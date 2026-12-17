import glob, os, re
bad=[]
for p in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/tables/progress_2026-11-07/*.md")):
    if os.path.basename(p) in ("TABLE_INDEX.md",): continue
    lines=[l.rstrip("\n") for l in open(p,encoding="utf-8") if l.strip().startswith("|")]
    counts=[]
    for l in lines:
        s=l.replace("\\|","\x00")
        counts.append(s.count("|"))
    if counts and len(set(counts))>1:
        bad.append((os.path.basename(p), len(lines), sorted(set(counts))))
print("tables checked:", len([p for p in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/tables/progress_2026-11-07/*.md") if os.path.basename(p)!="TABLE_INDEX.md"]))
print("col mismatches:", len(bad))
for b in bad: print(" ", b)
