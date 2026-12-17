import json
m = json.load(open("D:/otus_program_data/otus_fastsim/priors/fsr_v1/jpsi_fsr_v1_manifest.json"))
print(list(m.keys()))
for k in ("generator","settings","diff_vs_base"):
    v = m.get(k)
    if k == "diff_vs_base":
        print("diff_vs_base lines:", len(v) if isinstance(v, str) else type(v))
        print(v[:600] if isinstance(v, str) else v)
    else:
        print(k, "=", json.dumps(v)[:700])
