import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
j = d["resonances"]["jpsi"]
print("anchor top", json.dumps(j.get("anchor"), ensure_ascii=False)[:1200])
c = [x for x in j["cells"] if x["label"] == "e0p2"][0]
print("cell e0p2 anchor", json.dumps(c.get("anchor"), ensure_ascii=False)[:800])
print("cell e0p2 status", c["status"], "n_acc", c["n_acc_noFSR"], c["n_acc_FSR"])
# scan all cells for ratio keys
seen = set()
for x in j["cells"]:
    if isinstance(x.get("anchor"), dict):
        seen |= set(x["anchor"].keys())
print("anchor keys seen", sorted(seen))
