import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J9_ort_cuda.json', encoding='utf-8'))
print(sorted(d.keys()))
print('available', d.get('available_providers'))
print('dll', json.dumps(d.get('dll_setup'))[:300])
for k,v in (d.get('models') or {}).items():
    print(k, json.dumps(v, ensure_ascii=False)[:300])

