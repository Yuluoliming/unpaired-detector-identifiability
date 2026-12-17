
import json, sys
sys.stdout.reconfigure(encoding='utf-8')
dm = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json'))
dd = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json'))
print('MC meta:', json.dumps(dm['meta'], ensure_ascii=False, indent=1)[:3000])
print('\nMC reference:', json.dumps(dm['reference'], ensure_ascii=False)[:900])
print('\nMC counts by (cat,role):')
from collections import Counter
c=Counter((b['category'],b['role']) for b in dm['bins'])
print(dict(c))
print('\nDATA meta:', json.dumps(dd['meta'], ensure_ascii=False, indent=1)[:1800])
print('\nDATA z reference:', json.dumps(dd['reference']['z'], ensure_ascii=False)[:500])
print('\nDATA z counts:', Counter((b['category'],b['role']) for b in dd['bins']['z']))
