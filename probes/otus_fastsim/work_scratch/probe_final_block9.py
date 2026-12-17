import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G4_fsr_anchor_impact.json", encoding="utf-8"))
m = d["resonances"]["jpsi"]["anchor"]["mixed_scope_reference"]
print("numerator:", json.dumps(m["numerator"], ensure_ascii=False)[:400])
print("denominator:", json.dumps(m["denominator"], ensure_ascii=False)[:600])
c = m["by_cell"][1]
print(json.dumps({k: c[k] for k in ("ieta","ipt","mu_err_frac","sigma_err_frac","ratio_mu","ratio_sigma","ratio_mu_err","ratio_sigma_err")}, ensure_ascii=False))
