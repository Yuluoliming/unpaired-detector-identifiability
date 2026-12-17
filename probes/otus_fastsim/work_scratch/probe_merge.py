import sys, os, glob
sys.path.insert(0, "code")
import t4c_k4_merge as M

raw = os.path.join(M.OUT, "raw", "443_nofsr")
files = sorted(glob.glob(os.path.join(raw, "*.csv")))
print("n files", len(files))
for fp in files[:6]:
    tag = os.path.basename(fp)[:-4]
    chain, seed = tag.split("_c")[-1].split("_")
    lp = os.path.join(raw, "logs", f"c{chain}_{seed}.log")
    b = M.parse_batch_line(lp)
    print(tag, "log exists", os.path.isfile(lp), "batch", None if b is None else b.get("stored"), "rows", sum(1 for _ in open(fp)) - 1)

timings = {}
for line in open(os.path.join(M.OUT, "timings.txt")):
    p = line.split()
    if len(p) == 8:
        timings[f"{p[0]}_{p[1]}_c{p[2]}_{p[3]}"] = p
print("timings keys", list(timings)[:6])
