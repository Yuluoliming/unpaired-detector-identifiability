import json,yaml
from pathlib import Path
m=yaml.safe_load(Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml').read_text(encoding='utf-8'))
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json'))
st=[x for x in r['results'] if x['status']=='STALE_ANCHOR']
out=[]
for i,x in enumerate(st):
 q=x['quantity']; t=x['text']; cand=[o for o in m['occurrences'] if o['quantity']==q and o['text']==t]
 out.append({'i':i,'q':q,'text':t,'sec':x['section'],'cands':cand})
Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/stale_full.json').write_text(json.dumps(out,indent=1,ensure_ascii=False),encoding='utf-8')
print(len(out))
