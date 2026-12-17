import glob,re,os
bad=[]
for p in sorted(glob.glob(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/tables/progress_2026-11-07/*.md")):
    lines=[l.rstrip() for l in open(p,encoding="utf-8")]
    i=0
    while i<len(lines):
        if lines[i].startswith("|") and i+1<len(lines) and set(lines[i+1].replace("|","").replace(" ","")) <= set("-:"):
            n=lines[i].count("|")
            j=i+2; rows=0
            while j<len(lines) and lines[j].startswith("|"):
                if lines[j].count("|")!=n:
                    bad.append((os.path.basename(p), j+1, n, lines[j].count("|"), lines[j][:70]))
                rows+=1
                j+=1
            i=j
        else:
            i+=1
for b in bad: print(b)
print("mismatches", len(bad))
