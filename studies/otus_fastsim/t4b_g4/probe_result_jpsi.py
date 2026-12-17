import json
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4b_g4\result_jpsi.json"
r = json.load(open(p))
print("keys", list(r.keys()))
print("n_pairs", r.get("n_pairs_noFSR"), r.get("n_pairs_FSR"))
print("insufficient", len(r.get("insufficient") or []))
for c in r["cells"]:
    print("cell", c["ieta"], c["ipt"], "nwin", c["fits"]["modelA"]["noFSR"].get("n_window"), c["fits"]["modelA"]["FSR"].get("n_window"),
          "conv", c["fits"]["modelA"]["noFSR"].get("converged"), c["fits"]["modelA"]["FSR"].get("converged"),
          "mu", c["fits"]["modelA"]["noFSR"].get("mu"), c["fits"]["modelA"]["FSR"].get("mu"),
          "sig", c["fits"]["modelA"]["noFSR"].get("sigma"), c["fits"]["modelA"]["FSR"].get("sigma"),
          "dmu", (c.get("dmu_over_mu") or {}).get("modelA"), "dsig", (c.get("dsigma_over_sigma") or {}).get("modelA"))
print("summary", json.dumps(r.get("summary"), indent=1)[:1500])
print("paired keys", json.dumps({k:v for k,v in (r.get("paired_z_check") or {}).items() if k!="cells"}, indent=1)[:2000])
print("anchor", json.dumps(r.get("anchor"), indent=1)[:1200])
