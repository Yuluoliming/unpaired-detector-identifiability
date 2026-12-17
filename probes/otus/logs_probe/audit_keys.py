import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/pilot_delphes/paired/pilot_audit.json"))
print("top keys:", list(d.keys()))
def walk(o, prefix="", depth=0):
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, prefix + "/" + str(k), depth + 1)
    elif isinstance(o, list):
        print(prefix, "LIST", len(o))
    else:
        low = prefix.lower()
        if any(s in low for s in ("declar", "z_score", "zscore", "ratio", "resolut", "width", "mean", "std")):
            print(prefix, "=", o)
walk(d)
