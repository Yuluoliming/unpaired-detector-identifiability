import json, datetime as dt
for s in ("jpsi", "psi2s", "ups1s"):
    m = json.load(open(rf"D:/otus_program_data/otus_fastsim/priors/fsr_v1/{s}_fsr_v1_manifest.json", encoding="utf-8"))
    npz = m["npz"]
    print(s, "npz keys", list(npz))
    print("  ", json.dumps({k: npz[k] for k in npz if k in ("path", "rows", "n_rows", "size_bytes", "sha256", "n")}, ensure_ascii=False))
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
for s in ("jpsi", "psi2s"):
    mk = d["resonances"][s]["mixed_scope_reference"]
    b = {"mu": (0, None, None), "sig": (0, None, None)}
    for c in mk["by_cell"]:
        for q, k in (("ratio_mu", "mu"), ("ratio_sigma", "sig")):
            for M in ("modelA", "modelB"):
                v = c[q].get(M)
                if v is not None and v > b[k][0]:
                    b[k] = (v, c["label"], M)
    print(s, {k: (round(v[0], 2), v[1], v[2]) for k, v in b.items()})
