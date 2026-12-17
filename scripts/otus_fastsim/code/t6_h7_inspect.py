import json
from pathlib import Path
b = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench\results_b0_gauss.json", encoding="utf-8"))
print("B0 keys:", list(b))
print("benchmark:", b["benchmark"], "| git:", b["git_commit"], "| schema:", b["schema_version"])
print("model:", {k: b["model"][k] for k in ("model_id","params_version","opset","sha256","size_bytes")})
print("params:", b["params"]["sha256"][:12], b["params"]["size_bytes"])
print("inputs:", {k: b["inputs"][k] for k in ("kind","split","split_index","rows_used","rows_available","columns")})
print("n_results:", len(b["results"]))
for r in b["results"]:
    print("%-12s %-5s %-13s n=%-8d med=%.6f min=%.6f  %.1f Mu/s" % (r["backend"], r["device"], r["thread_mode"], r["batch"], r["median_s"], r["min_s"], r["muons_per_s_median"]))
print("notes:", *b["notes"], sep="\n  ")
s = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench\results_stub_gauss.json", encoding="utf-8"))
print("\nSTUB input:", {k: s["inputs"].get(k) for k in ("kind","split","rows_used","rows_available")})
for r in s["results"]:
    print("%-12s %-5s %-13s n=%-8d med=%.6f  %.1f Mu/s" % (r["backend"], r["device"], r["thread_mode"], r["batch"], r["median_s"], r["muons_per_s_median"]))
