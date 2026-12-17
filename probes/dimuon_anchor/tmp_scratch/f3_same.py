import json
from pathlib import Path
d=json.loads(Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json').read_text())
print(json.dumps(d['benchmark_table'],indent=1)[:4000])
print('NOTE',d['benchmark_note'])
print('COMMON',json.dumps(d['benchmark_common_cells'],indent=1)[:1000])
