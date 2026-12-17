
import os, re, glob
base = r"D:/otus_program_data/otus_fastsim/priors/biased_v1/raw/443_fsr"
fs = sorted(os.path.basename(f) for f in glob.glob(base+"/*.csv"))
c2 = [f for f in fs if "_c2_" in f]
print("n_files", len(fs), "c2 files:", c2)
for ch in range(5):
    ss = sorted(int(re.match(r".*_c%d_(\d+)\.csv$"%ch, f).group(1)) for f in fs if "_c%d_"%ch in f)
    print("chain", ch, "n", len(ss), "seeds", ss[:6], "...", ss[-3:] if ss else "")
lg = sorted(glob.glob(base+"/logs/*.log"))
print("logs", len(lg))
c2logs = [p for p in lg if os.path.basename(p).startswith("c2_")]
print("c2 logs", [os.path.basename(p) for p in c2logs])
for p in c2logs[:6]:
    t = open(p, encoding="utf-8", errors="replace").read()
    print("---", os.path.basename(p), "size", os.path.getsize(p))
    print(t[-800:])
