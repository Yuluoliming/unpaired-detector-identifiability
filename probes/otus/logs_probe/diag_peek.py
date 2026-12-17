import json
p = r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/diagnostic_power/_selfcheck/results.json"
d = json.load(open(p, encoding="utf-8"))
print("keys:", list(d.keys()))
def peek(obj, name, depth=0):
    if depth > 2: return
    if isinstance(obj, dict):
        keys=list(obj.keys())[:6]
        print("  "*depth+name, "dict keys:", keys)
        for k in keys[:2]:
            peek(obj[k], str(k), depth+1)
    elif isinstance(obj, list):
        print("  "*depth+name, "list", len(obj))
    else:
        print("  "*depth+name, "=", obj)
peek(d, "root")
