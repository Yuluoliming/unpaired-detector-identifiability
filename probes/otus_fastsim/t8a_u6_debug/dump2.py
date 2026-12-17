import json, io
d = json.load(io.open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_old_compare.json', encoding='utf-8'))
print('legacy tags:', json.dumps(d['legacy_problem_tags'], ensure_ascii=False)[:1200])
h = json.load(io.open(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_data_hist.json', encoding='utf-8'))
print('hist keys:', list(h.keys()))
for k in h:
    if k not in ('cells','hist'):
        print(k, json.dumps(h[k], ensure_ascii=False)[:300])
