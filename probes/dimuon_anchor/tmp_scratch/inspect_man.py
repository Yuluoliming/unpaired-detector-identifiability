# -*- coding: utf-8 -*-
import json,yaml
for p in ['D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/manifest.json','D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_ss_v1/manifest.json']:
    d=json.load(open(p,encoding='utf-8'))
    print('###',p)
    print(json.dumps(d,indent=1)[:1200])
m=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
for qid in ['dataset_shards','dataset_n_events','dataset_n_shards','ss_n_pairs']:
    print(qid,m['quantities'][qid])
