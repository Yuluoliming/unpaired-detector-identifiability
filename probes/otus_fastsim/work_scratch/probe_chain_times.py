
import os, re, glob, time, collections
base = r"D:/otus_program_data/otus_fastsim/priors/biased_v1/raw"
for d in ["443_nofsr","443_fsr","100443_nofsr","100443_fsr","553_nofsr","553_fsr"]:
    p = os.path.join(base,d)
    rows = []
    for f in glob.glob(p+"/*.csv"):
        b = os.path.basename(f)
        m = re.match(r".*_c(\d+)_(\d+)\.csv$", b)
        rows.append((int(m.group(1)), int(m.group(2)), os.path.getmtime(f)))
    ch = collections.defaultdict(list)
    for c,s,mt in rows: ch[c].append((s,mt))
    print("==", d)
    for c in sorted(ch):
        v = sorted(ch[c])
        print("  chain", c, "n", len(v), "last_seed", v[-1][0], "last_mtime", time.strftime("%H:%M:%S", time.gmtime(v[-1][1])))
