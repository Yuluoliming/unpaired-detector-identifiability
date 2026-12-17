import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_2_gen_donor.json',encoding='utf-8'))
print(list(d.keys()))
for k in ['comparison_gen_donor','comparison_reco_donor','gen_minus_reco_pp','conclusion']:
    v=d.get(k)
    print('---',k)
    print(json.dumps(v,indent=1)[:900] if v is not None else 'None')