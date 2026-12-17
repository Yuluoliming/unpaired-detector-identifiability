import json, datetime as dt
# driver timings
for f in (r"D:/otus_program_data/otus_fastsim/priors/fsr_v1/driver.log",):
    print(open(f, encoding="utf-8").read().strip())
tl = open(r"D:/otus_program_data/otus_fastsim/priors/fsr_v1/timings.txt", encoding="utf-8").read().strip().splitlines()
print("timings lines", len(tl)); print("first", tl[0]); print("last", tl[-1])
# manifests
for s in ("jpsi", "psi2s", "ups1s"):
    m = json.load(open(rf"D:/otus_program_data/otus_fastsim/priors/fsr_v1/{s}_fsr_v1_manifest.json", encoding="utf-8"))
    print(s, "rows", m["npz"]["n_rows"], "sha", m["npz"]["sha256"][:16])
# g4 maxima jpsi/psi2s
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
    print(s, b)
