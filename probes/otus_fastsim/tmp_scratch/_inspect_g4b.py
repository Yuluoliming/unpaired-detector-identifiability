import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
for reg, r in d["resonances"].items():
    print("==", reg)
    print("  n_pairs_noFSR", r.get("n_pairs_noFSR"), "n_pairs_FSR", r.get("n_pairs_FSR"))
    acc = r.get("acceptance", {})
    for k, v in acc.items():
        if isinstance(v, dict):
            print("   acc." + k, {kk: v[kk] for kk in list(v)[:8]})
        else:
            print("   acc." + k, v)
