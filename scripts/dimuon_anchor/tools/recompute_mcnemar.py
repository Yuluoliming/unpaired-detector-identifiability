"""Exact McNemar p-value for the soft-estimator discordant pass counts (Table I comparison).

Reads results/ml/paired_bootstrap_table1.json and writes results/provenance/mcnemar_soft.json.
Two-sided exact test: p = min(1, 2 * P(X <= min(b, c))), X ~ Binomial(b + c, 1/2).
"""
import json
from math import comb
from pathlib import Path
src = Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/paired_bootstrap_table1.json')
d = json.loads(src.read_text(encoding='utf-8'))['table1']['soft_core']['discordant']
b, c = int(d['family_only']), int(d['network_only'])
n, k = b + c, min(b, c)
p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
out = {'source': str(src).replace('\\', '/'), 'family_only': b, 'network_only': c, 'n_discordant': n,
       'test': 'two-sided exact McNemar (binomial, p=1/2)', 'p_value': p}
Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance').mkdir(parents=True, exist_ok=True)
Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/provenance/mcnemar_soft.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
print(out)
