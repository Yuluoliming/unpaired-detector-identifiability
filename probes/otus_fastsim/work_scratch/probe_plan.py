
import os, re, collections
base = r"D:/otus_program_data/otus_fastsim/priors/biased_v1"
print("=== plan.txt")
print(open(os.path.join(base,"plan.txt"), encoding="utf-8", errors="replace").read())
print("=== plan.json head")
pj = os.path.join(base,"plan.json")
if os.path.exists(pj):
    print(open(pj, encoding="utf-8", errors="replace").read()[:600])
for d in ["443_nofsr","443_fsr","100443_nofsr","100443_fsr","553_nofsr","553_fsr"]:
    p = os.path.join(base,"raw",d)
    fs = [f for f in os.listdir(p) if f.endswith(".csv")]
    ch = collections.Counter()
    seeds = []
    for f in fs:
        m = re.match(r".*_c(\d+)_(\d+)\.csv$", f)
        if m:
            ch[int(m.group(1))] += 1
            seeds.append(int(m.group(2)))
    print(d, "files", len(fs), "per_chain", dict(sorted(ch.items())), "seed_min", min(seeds) if seeds else None, "seed_max", max(seeds) if seeds else None)
