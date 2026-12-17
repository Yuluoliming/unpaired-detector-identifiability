# -*- coding: utf-8 -*-
import json, os, math
from collections import Counter

K6 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4c", "K6_fsr_impact_per_cell.json")
K5 = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T4c", "K5_crosscheck.json")

def load(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)

def fmt(x, n=6):
    return "null" if x is None else ("%.*g" % (n, x))

k6 = load(K6)
print("K6_TOP", sorted(k6.keys()))
print("K6_STATUS", k6.get("status"), "generated", k6.get("generated_at_utc"), "variant", k6.get("variant"))
print("K6_SIZE", os.path.getsize(K6))

for st in ("jpsi", "psi2s", "ups1s"):
    r = k6["resonances"][st]
    print("\n=== K6", st, "keys", sorted(r.keys()))
    cells = r["cells"]
    print("status_counts", dict(Counter(c["status"] for c in cells)))
    print("n_cells", len(cells), "n_events", r.get("n_events_noFSR"), r.get("n_events_FSR"))
    for model in ("modelA", "modelB"):
        for q in ("dmu_over_mu", "dsigma_over_sigma"):
            vals = [c[q][model]["value"] for c in cells if c.get(q, {}).get(model, {}).get("value") is not None]
            print("percell", model, q, "n_finite", len(vals),
                  "min", fmt(min(vals)) if vals else None, "max", fmt(max(vals)) if vals else None)
            if vals:
                lo = min(vals); hi = max(vals)
                print("   lo_cells", [c["label"] for c in cells if c[q][model]["value"] == lo][:5])
                print("   hi_cells", [c["label"] for c in cells if c[q][model]["value"] == hi][:5])
    for model in ("modelA", "modelB"):
        for q in ("dmu_over_mu", "dsigma_over_sigma"):
            vals = [(c["label"], c[q][model]["value"]) for c in cells
                    if c["status"] in ("ok", "low_statistics") and c.get(q, {}).get(model, {}).get("value") is not None]
            print("fit_able", model, q, "n", len(vals),
                  "min", fmt(min(v for _, v in vals)) if vals else None,
                  "max", fmt(max(v for _, v in vals)) if vals else None)
            if vals:
                print("   lo", min(vals, key=lambda t: t[1]), "hi", max(vals, key=lambda t: t[1]))
    print("pooled type", type(r["pooled"]).__name__)
    for pr in r["pooled"]:
        print("pooled", pr.get("tier"), "status", pr.get("status"), "n", pr.get("n_pairs_noFSR"), pr.get("n_pairs_FSR"))
        for model in ("modelA", "modelB"):
            for q in ("dmu_over_mu", "dsigma_over_sigma"):
                d = pr.get(q, {}).get(model, {})
                print("  ", model, q, "value", fmt(d.get("value")), "err", fmt(d.get("err")), "err_indep", fmt(d.get("err_indep")), "err_paired_mom", fmt(d.get("err_paired_moments")))
    if st == "jpsi":
        print("anchor_ratio max:")
        for q in ("ratio_mu", "ratio_sigma"):
            rows = []
            for c in cells:
                ar = c.get("anchor_ratio", {})
                if not ar.get("usable"):
                    continue
                dd = ar.get(q, {})
                for model in ("modelA", "modelB"):
                    v = dd.get(model) if isinstance(dd, dict) else None
                    if finite(v):
                        rows.append((v, c["label"], model, ar.get("reason")))
            rows.sort(reverse=True)
            print(q, rows[:8], "n", len(rows))
    print("summary", json.dumps(r.get("summary"), ensure_ascii=False)[:2000])

print("\n\n=== K5 ===")
print("K5_TOP", sorted(k5.keys()))
print("K5_SIZE", os.path.getsize(K5), "status", k5.get("status"), "variant", k5.get("variant"))
print("verdict", json.dumps(k5.get("verdict"), ensure_ascii=False)[:5000])
print("peaks type", type(k5.get("peaks")).__name__)
peaks = k5.get("peaks")
if isinstance(peaks, dict):
    iterp = [(st, pk) for st, pk in peaks.items()]
elif isinstance(peaks, list):
    iterp = [(pk.get("state"), pk) for pk in peaks]
else:
    iterp = []
for st, pk in iterp:
    print("\n--- K5 peaks", st, "keys", sorted(pk.keys()))
    print("status", pk.get("status"), "n_cells", len(pk.get("cells", [])))
    for side, sm in pk.get("summary", {}).items():
        print("side", side, "summary", json.dumps(sm, ensure_ascii=False)[:2500])
    rows=[]
    for c in pk.get("cells", []):
        for side in ("noFSR","FSR"):
            for model in ("modelA","modelB"):
                for q in ("mu","sigma"):
                    d = c.get(side, {}).get(model, {}).get(q, {})
                    p = d.get("pull") if isinstance(d, dict) else None
                    if finite(p):
                        rows.append((abs(p), p, c.get("label"), side, model, q,
                                     d.get("unbiased",{}).get("value") if isinstance(d.get("unbiased"),dict) else None,
                                     d.get("biased",{}).get("value") if isinstance(d.get("biased"),dict) else None))
    rows.sort(reverse=True)
    print("top pulls")
    for row in rows[:20]:
        print(row)
    print("n_measured",len(rows))
    g4rows=[]
    for c in pk.get("cells", []):
        if c.get("g4_status") == "ok":
            g4rows.append((c.get("label"), {side:[(m,q,c.get(side,{}).get(m,{}).get(q,{}).get("pull")) for m in ("modelA","modelB") for q in ("mu","sigma") if finite(c.get(side,{}).get(m,{}).get(q,{}).get("pull"))] for side in ("noFSR","FSR")}))
    print("g4_ok_cells", g4rows)
print("\nK5 kinematics top-level", type(k5.get("kinematics")).__name__)
print(json.dumps(k5.get("kinematics", {}), ensure_ascii=False)[:12000])
