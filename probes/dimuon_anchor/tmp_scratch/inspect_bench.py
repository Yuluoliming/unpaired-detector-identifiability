# -*- coding: utf-8 -*-
import json
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json',encoding='utf-8'))
print(json.dumps(d['benchmark_table'],indent=1)[:5000])
print('COMMON',d['benchmark_common_cells'][:3] if isinstance(d['benchmark_common_cells'],list) else d['benchmark_common_cells'])
print('NOTE',d.get('benchmark_note'))
