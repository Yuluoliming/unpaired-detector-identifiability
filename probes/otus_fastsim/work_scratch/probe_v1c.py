import json
d = json.load(open("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json", encoding="utf-8"))
c = d["evt_gen_category"]
print(list(c.keys()))
for k, v in c.items():
    if k in ("encoding","rule","tau_status_choice","electron_status_choice"):
        continue
    print(k, "=", json.dumps(v, ensure_ascii=False)[:400])
