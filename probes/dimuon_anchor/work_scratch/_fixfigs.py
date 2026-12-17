
import re
p="C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py"
s=open(p,encoding="utf-8").read()
s2=s.replace('results" / "ml" / "v10_fixedboost" / "hist_validation.json','results" / "ml" / "v26_meanlim" / "hist_validation.json')
assert s2!=s
open(p,"w",encoding="utf-8").write(s2)
p="C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_paper_figs.py"
s=open(p,encoding="utf-8-sig").read()
s2=s.replace('"neural_response_v7.pt"','"neural_response_v26_meanlim.pt"')
assert s2!=s
open(p,"w",encoding="utf-8").write(s2)
import json
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"))
print(d.get("tolerance"), list(d["regions"]["jpsi"].keys())[:5], d["regions"]["jpsi"]["rows"][0].keys())
