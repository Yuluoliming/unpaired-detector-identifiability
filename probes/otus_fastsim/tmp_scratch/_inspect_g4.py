import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
print("top:", list(d.keys())[:20])
def walk(o, p="", depth=0):
    if depth > 2: return
    if isinstance(o, dict):
        for k, v in list(o.items())[:12]:
            print("  "*depth, p + "." + k, type(v).__name__, (len(v) if hasattr(v,"__len__") else ""))
            walk(v, p + "." + k, depth+1)
walk(d)
