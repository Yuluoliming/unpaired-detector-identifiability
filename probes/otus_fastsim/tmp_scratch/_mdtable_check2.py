import glob,re,os
bad=[]
for p in sorted(glob.glob(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/tables/progress_2026-11-07/*.md")):
    lines=[l.rstrip("\n") for l in open(p,encoding="utf-8")]
    cnt=lambda s: s.replace("\\|","").count("|")
    i=0
    while i<len(lines):
        if lines[i].startswith("|") and i+1<len(lines) and set(lines[i+1].replace("|","").replace(" ","")) <= set("-:"):
            n=cnt(lines[i]); j=i+2
            while j<len(lines) and lines[j].startswith("|"):
                if cnt(lines[j])!=n:
                    bad.append((os.path.basename(p), j+1, n, cnt(lines[j])))
                j+=1
            i=j
        else:
            i+=1
for b in bad: print(b)
print("mismatches", len(bad))
