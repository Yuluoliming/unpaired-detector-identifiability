import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
print("top keys", list(d))
for s in ("jpsi", "psi2s", "ups1s"):
    r = d["resonances"][s]
    print(s, "mixed is", type(r.get("mixed_scope_reference")), "anchor top keys", list(r.get("anchor") or {}))
    sm = json.dumps(r, ensure_ascii=False)
    idx = sm.find("10.7")
    print("  contains 10.7?", idx)
# does any big ratio exist?
def walk(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, path + "/" + k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            walk(v, path + f"[{i}]")
    elif isinstance(o, (int, float)) and not isinstance(o, bool):
        if 8 < abs(o) < 60 and ("ratio" in path):
            print("HIT", path, o)
walk(d)
