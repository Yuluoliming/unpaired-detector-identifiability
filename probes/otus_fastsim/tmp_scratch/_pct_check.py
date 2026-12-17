import glob,re,os
pat=re.compile(r"-?\d+\.\d{3,}\s*%")
for p in sorted(glob.glob(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/tables/progress_2026-11-07/*.md")):
    hits=[(m.group(0)) for m in pat.finditer(open(p,encoding="utf-8").read())]
    if hits:
        from collections import Counter
        print(os.path.basename(p), len(hits), Counter(hits).most_common(4))
