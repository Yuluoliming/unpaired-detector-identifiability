import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json", encoding="utf-8"))
print("top:", list(d.keys()))
def show(o, p="", depth=0):
    if depth>2: return
    if isinstance(o, dict):
        for k,v in list(o.items())[:8]:
            print("  "*depth, p+"."+k, type(v).__name__)
            show(v, p+"."+k, depth+1)
show(d)
