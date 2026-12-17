
import json
g=json.load(open("D:/otus_program_data/otus_fastsim/derived/caliber_Bprime/golden_values_Bprime_Aprime.json",encoding="utf-8"))
print("r_k keys", list(g["r_k"]))
for cid in g["r_k"]:
    print(cid, json.dumps(g["r_k"][cid], ensure_ascii=False)[:600])
