# -*- coding: utf-8 -*-
import yaml
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
want=['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper_figure_index.json','D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_ss_v1/manifest.json','D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/manifest.json']
for qid,q in d['quantities'].items():
    s=q.get('source') or {}
    if str(s.get('file','')).replace('\\','/') in want:
        print(qid, s)
