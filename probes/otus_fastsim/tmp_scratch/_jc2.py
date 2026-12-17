import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J9_ort_cuda.json', encoding='utf-8'))
print('batch', d['batch'], 'dev', d['device'], 'repeats', d['repeats'])
print('timing_definition', json.dumps(d.get('timing_definition'), ensure_ascii=False)[:300])
for r in d['results']:
    print(json.dumps(r, ensure_ascii=False)[:400])

