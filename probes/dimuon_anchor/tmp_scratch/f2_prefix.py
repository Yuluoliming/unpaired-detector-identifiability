import yaml,collections,os
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
prefix=collections.Counter(); npzs=[]; files=set()
for qid,q in d['quantities'].items():
    s=q.get('source') or {}
    f=str(s.get('file',''))
    if not f: continue
    files.add(f)
    prefix[f.split('/')[0]]+=1
    if f.endswith('.npz'): npzs.append((qid,f,s.get('kind'),s.get('array')))
print(prefix)
print('npz sources:')
for x in npzs: print(x)
print('n files',len(files))
for f in sorted(files):
    if f.startswith(('docs/','work/')): print(f, os.path.getsize(f) if os.path.exists(f) else 'MISSING')
