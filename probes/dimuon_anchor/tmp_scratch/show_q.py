import yaml,json,sys
from pathlib import Path
m=yaml.safe_load(Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml').read_text(encoding='utf-8'))
names=sys.argv[1:]
for n in names:
 print('\n##',n); print(json.dumps(m['quantities'].get(n),indent=1,ensure_ascii=False))
 print('OCC:');
 for o in m['occurrences']:
  if o['quantity']==n: print(json.dumps(o,ensure_ascii=False)[:800])
