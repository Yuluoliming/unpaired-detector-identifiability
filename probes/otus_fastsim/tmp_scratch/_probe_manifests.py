
import json, os
for d in ["D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1", "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1"]:
    print("==", d)
    p0 = d
    for sub in sorted(os.listdir(p0)):
        p = os.path.join(p0, sub)
        if not os.path.isdir(p):
            continue
        mp = os.path.join(p, "manifest.json")
        if not os.path.exists(mp):
            continue
        man = json.load(open(mp, encoding="utf-8"))
        t = man.get("timing") or {}
        keys = [k for k in t if isinstance(t[k], (int, float))]
        print(sub, "n_rows", man.get("n_rows"), "n_files", len(man.get("shards", [])), "size_GB",
              round(man.get("total_size_bytes", 0) / 1e9, 3), {k: round(t[k], 1) for k in keys})
