import json,re,yaml
from pathlib import Path
m=yaml.safe_load(Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml').read_text(encoding='utf-8'))
cur=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8')
def col(s): return re.sub(r'\s+',' ',s).strip()
cc=col(cur)
r=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json'))
stale=[x for x in r['results'] if x['status']=='STALE_ANCHOR']
repls=[
 ('a $14.4\\times$','a $14.7\\times$'),
 ('The $14.4\\times$','The $14.7\\times$'),
 ('to $10^{-13}$','to $1.1\\times10^{-13}$'),
 ('at the median pair $p_T$ of $26$~GeV','at a pair $p_T$ of $25$~GeV'),
 ('range $0.18$--$3.6\\%$','range $0.17$--$3.6\\%$'),
 ('the forward cells with $2$--$4\\%$ anchor errors','the four cells with $2.7$--$3.6\\%$ anchor errors (three of the 3.5--5~GeV cells and one 40--200~GeV cell)'),
 ('a $66\\%$ excess','a $70\\%$ excess'),
 ('component, 638--1165~MeV','component, 638.5--1165~MeV'),
 (', not $1.5\\%$',''),
 ('3.5~GB','3.7~GB'),
]
ok=0
for i,x in enumerate(stale):
 q=x['quantity']; text=x['text']
 cand=[o for o in m['occurrences'] if o.get('quantity')==q and o.get('text')==text]
 a=cand[0]['anchor'] if cand else ''
 b=a
 for u,v in repls: b=b.replace(u,v)
 n=cc.count(b)
 if n==1: ok+=1
 print(i,q,repr(text),'->',n, b[:120])
print('OK',ok,'of',len(stale))
