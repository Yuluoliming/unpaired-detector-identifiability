
import json
j=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"))
print(json.dumps(j["overall_primary"],indent=1)[:800])
print("regions keys", list(j["regions"].keys()))
for k,v in j["regions"].items():
    print(k, {kk:(vv if not isinstance(vv,(list,dict)) else type(vv).__name__) for kk,vv in v.items()})
