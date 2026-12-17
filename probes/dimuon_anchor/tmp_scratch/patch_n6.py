# -*- coding: utf-8 -*-
import yaml
from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml")
d=yaml.safe_load(p.read_text(encoding="utf-8"))
q=d["quantities"]
for k,key in (("fitted_a0","a0"),("fitted_b","b"),("fitted_eta","s_eta")):
    q[k]["source"]["path"]=["expansion_point","marginal_fitted_measured_19_theta0_normalisation","values",key]
q["agreement_directions"]["expr"]="sum(1 for a,b in ((q[\"fisher_sig_analytic\"][0],q[\"fisher_sig_numeric\"][0]),(q[\"fisher_sig_analytic\"][1],q[\"fisher_sig_numeric\"][1]),(q[\"fisher_sig_analytic\"][2],q[\"fisher_sig_numeric\"][2]),(q[\"fisher_sig_analytic\"][3],q[\"fisher_sig_numeric\"][3])) if abs(b/a-1)<=0.15)"
p.write_text(yaml.safe_dump(d,allow_unicode=True,sort_keys=False,width=200),encoding="utf-8")
print("patched")
