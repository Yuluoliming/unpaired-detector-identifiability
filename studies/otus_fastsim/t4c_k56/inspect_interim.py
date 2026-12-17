import json, os, statistics
K6 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56", "K6_interim.json")
K5 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56", "K5_interim.json")
with open(K6, encoding="utf-8") as f:
    k6 = json.load(f)
print("K6 variant", k6.get("variant"), "status", k6.get("status"), "timing", k6.get("timing_s"))
for st, rec in k6["resonances"].items():
    cells = rec["cells"]
    counts = {}
    for c in cells:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    neff = [c["n_eff_noFSR"] for c in cells] + [c["n_eff_FSR"] for c in cells]
    neff_ok = sum(1 for c in cells if min(c["n_eff_noFSR"], c["n_eff_FSR"]) >= 200)
    print("\n", st, "status", rec.get("status"), "counts", counts, "n_eff min/med/max", min(neff), statistics.median(neff), max(neff), "cells both>=200", neff_ok)
    pooled = rec["pooled"]
    print(" pooled type", type(pooled).__name__, "len", len(pooled))
    for tr in pooled:
        print("  tier", tr.get("tier"), "status", tr.get("status"), "n", tr.get("n_pairs_noFSR"), tr.get("n_pairs_FSR"))
        for m in ("modelA", "modelB"):
            dmu = tr.get("dmu_over_mu", {}).get(m)
            dsg = tr.get("dsigma_over_sigma", {}).get(m)
            print("    ", m, "dmu", dmu, "dsigma", dsg)
    print(" summary", json.dumps(rec.get("summary", {}), ensure_ascii=False)[:1500])
print("\nK6 top keys", list(k6.keys()))
print("method keys", list(k6.get("method", {}).keys()))

with open(K5, encoding="utf-8") as f:
    k5 = json.load(f)
print("\nK5 variant", k5.get("variant"), "status", k5.get("status"), "top keys", list(k5.keys()))
kin = k5.get("kinematics", {})
print("kin type", type(kin).__name__, "len", len(kin) if hasattr(kin, "__len__") else None)
if isinstance(kin, dict):
    for st, rec in kin.items():
        print("\n", st, "rec keys", list(rec.keys()) if isinstance(rec, dict) else type(rec).__name__)
        print(json.dumps(rec, ensure_ascii=False)[:1200])
elif isinstance(kin, list):
    for rec in kin[:1]:
        print(json.dumps(rec, ensure_ascii=False)[:2000])
peaks = k5.get("peaks", {})
print("\npeaks type", type(peaks).__name__)
if isinstance(peaks, dict):
    for st, rec in peaks.items():
        print("\n", st, "keys", list(rec.keys()) if isinstance(rec, dict) else type(rec).__name__)
        print(json.dumps(rec, ensure_ascii=False)[:1500])
print("\nverdict", json.dumps(k5.get("verdict"), ensure_ascii=False)[:3000])
