import json
def walk(o, p="", d=0, maxd=3):
    if d > maxd:
        return
    if isinstance(o, dict):
        for k, v in o.items():
            t = type(v).__name__
            if isinstance(v, (dict, list)):
                n = len(v)
                print(f"{p}.{k} <{t} n={n}>")
                if isinstance(v, dict):
                    walk(v, f"{p}.{k}", d + 1, maxd)
                elif v and isinstance(v[0], dict):
                    print(f"   [0] keys: {list(v[0].keys())[:22]}")
            else:
                print(f"{p}.{k} = {v!r}"[:200])
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W3_upsilon_full.json"]:
    print("=" * 20, f)
    with open(f, encoding="utf-8") as fh:
        walk(json.load(fh))
