import json, yaml, re
from pathlib import Path
m=yaml.safe_load(Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml').read_text(encoding='utf-8'))
qs=m['quantities']; occs=m['occurrences']
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json'))
stale=[x for x in r['results'] if x['status']=='STALE_ANCHOR']
# map qid+text to occurrence index (multiple)
old=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_r3fix4').read_text(encoding='utf-8')
def collapse(s): return re.sub(r'\s+',' ',s).strip()
oc=collapse(old)
for i,x in enumerate(stale):
    q=x['quantity']; text=x['text']
    cand=[o for o in occs if o.get('quantity')==q and o.get('text')==text]
    print('\n###',i,q,repr(text),'cands',len(cand))
    for o in cand[:2]:
        a=o['anchor']; s=oc.find(a); line=old.count('\n',0,s)+1 if s>=0 else None
        print('OLDANCHOR line',line,'len',len(a),':',a[:350].replace('\n',' '))
