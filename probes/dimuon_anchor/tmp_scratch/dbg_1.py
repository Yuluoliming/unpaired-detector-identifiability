import json,csv,re
raw=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
pos=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences_pos.json',encoding='utf-8'))
rows={r['occ_id']:r for r in csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv',encoding='utf-8'))}
for oid in ['occ_0157']:
 p0=int(pos[oid]); t=rows[oid]['text']; print(oid,p0,repr(t),repr(raw[p0-60:p0+60]))
 def collapse(s): return re.sub(r'\s+',' ',s).strip()
 for L in (25,40,60):
  s=max(0,p0-L)
  while s>0 and not raw[s-1].isspace(): s-=1
  for E in (5,12,25):
   e=min(len(raw),p0+len(t)+E)
   while e<len(raw) and not raw[e].isspace(): e+=1
   c=collapse(raw[s:e]); print(L,E,repr(c),c.count(t))
