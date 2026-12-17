import json
d = json.load(open("D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_params_v2.json", encoding="utf-8"))
print("TOP:", list(d.keys()))
for k, v in d.items():
    if isinstance(v, dict):
        print(k, "<dict>", list(v.keys())[:12])
    elif isinstance(v, list):
        print(k, "<list>", len(v), (v[0] if v and not isinstance(v[0], (dict, list)) else (list(v[0].keys()) if v and isinstance(v[0], dict) else "")))
    else:
        print(k, "=", repr(v)[:150])
