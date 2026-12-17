
import json,hashlib
d=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_b0_crossprocess.json',encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()
refsha=sha(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/cache_h4/sample_b0_val.npz')
print('reference npz sha match JSON:',refsha==d['reference']['sha256'], 'size',d['reference']['size_bytes'])
# compare cell_table against per-record nested lists
by={}
for c in d['cell_table']:
    by.setdefault((c['record_key'],c['comparison']),[]).append(c)
ok=True; n=0
for r in d['records']:
    for name in ('b0_vs_truth','truth_vs_12353_val'):
        rows=by[(r['record_key'],name)]
        nested=r[name]['cells']
        for a,b in zip(rows,nested):
            n+=1
            for f in ('cell','label','N_truth','N_model','offset','width','d_f3','d_f5'):
                if a[f]!=b[f]: ok=False; print('MISMATCH',r['record_key'],name,f,a[f],b[f])
print('cell_table vs records nested rows compared',n,'all match',ok)
print('cell_table rows total',len(d['cell_table']))
print('records statuses',[(r['record_key'],r['status']) for r in d['records']])
print('flags bits nonzero records',[(r['record_key'],r['flags']['n_nonzero'],r['flags']['bits']) for r in d['records']])
print('q_reco_mismatch',[(r['record_key'],r['q_reco_mismatch']) for r in d['records']])
print('nonfinite',[(r['record_key'],r['n_nonfinite']) for r in d['records']])
