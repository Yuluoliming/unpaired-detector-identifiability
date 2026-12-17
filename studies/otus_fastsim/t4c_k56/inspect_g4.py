
import json, os
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json"
d = json.load(open(p, encoding="utf-8"))
j = d["resonances"]["jpsi"]
print("keys:", list(j.keys()))
print("n cells:", len(j["cells"]), [c["label"] for c in j["cells"]])
a = j["anchor"]
print("anchor keys:", list(a.keys()))
print("anchor cells n:", len(a.get("cells", [])))
print(json.dumps(a["cells"][0], ensure_ascii=False)[:600])
print("---- pooled keys:", list(j["pooled"].keys()))
r = j["pooled"]["eta_acc"]
print("eta_acc keys:", list(r.keys()))
print({m: {s: {"mu": round(r["fits"][m][s]["mu"],9), "sigma": round(r["fits"][m][s]["sigma"],9), "nw": r["fits"][m][s]["n_window"], "conv": r["fits"][m][s]["converged"]} for s in ("noFSR","FSR")} for m in ("modelA","modelB")})
print("dmu:", r["dmu_over_mu"])
