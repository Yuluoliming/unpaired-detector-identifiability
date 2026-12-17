import yaml, os
from pathlib import Path
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
files={}
for qid,q in d['quantities'].items():
    s=q.get('source') or {}
    f=s.get('file')
    if f:
        f=f.replace('\\','/')
        files.setdefault(f,[]).append(qid)
rows=[]
for f,ids in sorted(files.items()):
    p=Path(f)
    exists=p.is_file()
    size=p.stat().st_size if exists else None
    rows.append((f,len(ids),exists,size))
print('unique',len(rows))
print('missing',sum(1 for r in rows if not r[2]))
print('npz',sum(1 for r in rows if r[0].endswith('.npz')))
print('size all MB',sum(r[3] for r in rows if r[3])/1e6)
print('size non-npz MB',sum(r[3] for r in rows if r[3] and not r[0].endswith('.npz'))/1e6)
for r in rows:
    print('%8s %-4s %s  %s' % (r[3] if r[3] is not None else 'MISS', 'npz' if r[0].endswith('.npz') else '', r[1], r[0]))
