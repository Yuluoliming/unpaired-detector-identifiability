
import json
j=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json"))
print(list(j.keys()))
for k,v in j.items():
    if isinstance(v,(list,dict)):
        print(k, type(v), len(v))
    else:
        print(k,v)
