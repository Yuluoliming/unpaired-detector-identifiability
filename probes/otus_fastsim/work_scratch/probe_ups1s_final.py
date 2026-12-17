import json, hashlib, os, numpy as np
man = json.load(open("D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1_manifest.json", encoding="utf-8"))
print("MANIFEST keys", list(man))
print("production", json.dumps(man["production"], ensure_ascii=False))
print("qc", json.dumps(man["qc"], ensure_ascii=False))
bat = json.load(open("D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1_batches.json", encoding="utf-8"))
print("BATCH keys", list(bat))
t = [b["wall_s"] for b in bat["batches"]]
print("wall_s n", len(t), "min", min(t), "max", max(t), "mean", sum(t)/len(t), "sum", sum(t))
print("seeds", bat["batches"][0]["seed"], bat["batches"][-1]["seed"])
print("acc per batch", [b["accepted"] for b in bat["batches"]][:3], "...", [b["accepted"] for b in bat["batches"]][-3:])
d = np.load("D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1.npz")
print("npz keys", len(d.files), d.files[:14])
for k in ("m", "pt", "y", "n_fsr_gamma", "e_fsr_gamma_sum", "m_onium"):
    a = d[k]
    print(k, "shape", a.shape, "dtype", a.dtype, "min", float(a.min()), "max", float(a.max()),
          "median", float(np.median(a)), "mean", float(a.mean()))
print("m_lt_9.3", float(np.mean(d["m"] < 9.3)), "m_8.5_9.0", float(np.mean((d["m"] >= 8.5) & (d["m"] < 9.0))))
print("frac_gamma>=1", float(np.mean(d["n_fsr_gamma"] >= 1)))
print("q1 all plus", bool(np.all(d["q1"] > 0)), "q1q2", sorted(set((d["q1"]*d["q2"]).tolist()))[:3])
print("max|y|", float(np.abs(d["y"]).max()), "max|eta|", float(max(np.abs(d["eta1"]).max(), np.abs(d["eta2"]).max())),
      "min pt", float(min(d["pt1"].min(), d["pt2"].min())))
print("sizes", os.path.getsize("D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1_manifest.json"),
      os.path.getsize("D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1_batches.json"))
