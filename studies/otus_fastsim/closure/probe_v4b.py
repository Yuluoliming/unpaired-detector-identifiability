import json
p=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V4_estimator.json',encoding='utf-8'))
c=p['comparison'] if 'comparison' in p else p.get('cases')
print(type(c))
print(json.dumps(c, indent=1)[:3000])