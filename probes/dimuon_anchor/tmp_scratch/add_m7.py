import yaml
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml')
d=yaml.safe_load(p.read_text(encoding='utf-8'))
d['occurrences'].append({'quantity':'network_only','anchor':'discordant pass counts (5 family-only, 4 network-only)','text':'4','nth':1,'round':'auto','section':'Benchmark'})
p.write_text(yaml.safe_dump(d,sort_keys=False,allow_unicode=True,width=1000),encoding='utf-8')
print('added',len(d['occurrences']))
