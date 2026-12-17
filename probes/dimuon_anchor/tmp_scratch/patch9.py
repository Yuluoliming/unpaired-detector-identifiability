# -*- coding: utf-8 -*-
import yaml,json
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml"
d=yaml.safe_load(open(p,encoding="utf-8"))
qs=d["quantities"]
qs["injection_width_low"]["source"]["path"]=["paper_comparison","paper_claim_21p6pct_provenance_detail","controlled_same_run_1e-4_to_1e-3","median_width_1e-4_MeV"]
qs["injection_width_high"]["source"]["path"]=["paper_comparison","paper_claim_21p6pct_provenance_detail","controlled_same_run_1e-4_to_1e-3","median_width_1e-3_MeV"]
qs["injection_width_rise_controlled"]={"category":"derived","description":"percent rise of the pseudo-data soft-core width over the controlled sigma_phi scan","expr":"(q[\"injection_width_high\"]/q[\"injection_width_low\"] - 1)*100"}
qs["anchor_width_low_reported"]["expr"]="np.median([a[\"sigma_MeV\"] for a in q[\"anchor_run0_sigmas\"]])"
qs["anchor_width_low_reported"]["description"]="median refit anchor width at the lowest injected sigma_phi"
qs["anchor_width_high_reported"]["expr"]="np.median([a[\"sigma_MeV\"] for a in q[\"anchor_run2_sigmas\"]])"
qs["anchor_width_high_reported"]["description"]="median refit anchor width at the highest injected sigma_phi"
qs["train12_rows"]={"category":"result","description":"per-cell training/closure width rows","source":{"kind":"json","file":"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json","path":["train12_rows"]}}
for o in d["occurrences"]:
    if o.get("quantity")=="injection_width_rise" and o.get("section","").startswith("Closure"):
        pass
# map occurrences by anchor text for 14.8
for o in d["occurrences"]:
    if o["quantity"]=="injection_width_rise" and o["text"]=="14.8":
        o["quantity"]="injection_width_rise_controlled"
open(p,"w",encoding="utf-8").write(yaml.safe_dump(d,allow_unicode=True,sort_keys=False,width=200))
print("patched")
