import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4b_g4\result_psi2s.json"
r = json.load(open(p))
for c in r["cells"]:
    print("cell", c["ieta"], c["ipt"], "nwin", c["fits"]["modelA"]["noFSR"].get("n_window"), c["fits"]["modelA"]["FSR"].get("n_window"),
          "conv", c["fits"]["modelA"]["noFSR"].get("converged"), c["fits"]["modelA"]["FSR"].get("converged"),
          "dmu", (c.get("dmu_over_mu") or {}).get("modelA"), "dsig", (c.get("dsigma_over_sigma") or {}).get("modelA"))
print("insufficient", r.get("insufficient"))
print("paired summary", json.dumps((r.get("paired_z_check") or {}).get("summary")))
print("seed_replicate", json.dumps(r.get("seed_replicate"), indent=1)[:800])
