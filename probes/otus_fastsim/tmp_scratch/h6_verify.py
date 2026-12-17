
import json,hashlib,os
import numpy as np

EV=r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/H6_b0_crossprocess.json'
d=json.load(open(EV,encoding='utf-8'))
ROOT=r'D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_v1'
GRID=d['records'][0]['b0_vs_truth']['cells']  # placeholders
ETA=np.array([0.0,0.6,1.2,1.8,2.4]); PT=np.array([3.5,5.0,8.0,15.0,40.0,200.0])
def cells_of(pt,eta,q):
    pt=np.asarray(pt,float); eta=np.asarray(eta,float); q=np.asarray(q)
    ie=np.searchsorted(ETA[1:-1],np.abs(eta),side='right')
    ip=np.searchsorted(PT[1:-1],pt,side='right')
    ok=(np.abs(eta)<ETA[-1])&(pt>=PT[0])&(pt<PT[-1])
    qb=(q<0).astype(np.int64)  # q=+1 -> 0 ; q=-1 -> 1
    c=np.where(ok,(ie*(PT.size-1)+ip)*2+qb,40).astype(np.int64)
    return c
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

# expected labels order
lbl=[f"eta{e}_pt{p}_q{'p' if qb==0 else 'm'}" for e in range(4) for p in range(5) for qb in (0,1)]

print('== a) n_rows / n_rows_pass_dxy vs my manifest ==')
for r in d['records']:
    k=r['record_key']
    m=json.load(open(os.path.join(ROOT,k,'manifest.json'),encoding='utf-8'))
    g=json.load(open(os.path.join(ROOT,k,'golden_values.json'),encoding='utf-8'))
    msha=sha(os.path.join(ROOT,k,'manifest.json')); gsha=sha(os.path.join(ROOT,k,'golden_values.json'))
    nrow_ok = (r['n_rows']==m['n_rows']==g['n_rows']['total'])
    pass_ok = (r['n_rows_pass_dxy']==m['n_rows_pass_dxy']==g['n_rows_pass_dxy']['total'])
    print(k, 'rows', r['n_rows'],m['n_rows'],g['n_rows']['total'],nrow_ok,
          '| pass',r['n_rows_pass_dxy'],m['n_rows_pass_dxy'],g['n_rows_pass_dxy']['total'],pass_ok,
          '| manifest_sha match', r['manifest']['sha256']==msha, '| golden_sha match', r['golden']['sha256']==gsha,
          '| npz sha match', all(sha(os.path.join(ROOT,k,f['file']))==f['sha256'] for f in r['files']))

print()
print('== b) b0_vs_truth 40 rows ==')
allok=True
for r in d['records']:
    k=r['record_key']; z=np.load(os.path.join(ROOT,k,'part-0000.npz'))
    m=z['pass_dxy']==1
    c=cells_of(z['gen_pt'][m],z['gen_eta'][m],z['gen_charge'][m])
    cnt=np.bincount(c,minlength=41)
    cells=r['b0_vs_truth']['cells']
    bad=[]; labels_ok=[c_['label'] for c_ in cells]==lbl
    for c_ in cells:
        if c_['N_truth']!=int(cnt[c_['cell']]) or c_['N_model']!=c_['N_truth']:
            bad.append((c_['cell'],c_['N_truth'],int(cnt[c_['cell']]),c_['N_model']))
    spot=[0,17,39]
    print(k,'rows',len(cells),'labels_ok',labels_ok,'bad_cells',len(bad),
          '| sum',sum(x['N_truth'] for x in cells),'in_grid',r['truth_stats']['cells_d4']['n_in_grid'],
          'outside',int(cnt[40]),r['truth_stats']['cells_d4']['n_outside'],
          '| spot',[(s,int(cnt[s]),cells[s]['N_truth']) for s in spot])
    if bad or not labels_ok: allok=False; print('  BAD',bad[:5])
print('b0_vs_truth table all-match:',allok)

print()
print('== c) truth_vs_12353_val ==')
ref=np.load(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/cache_h4/sample_b0_val.npz')
myref=cells_of(ref['gen_pt'],ref['gen_eta'],ref['gen_q'])
refcnt=np.bincount(myref,minlength=41)
print('reference n',d['reference']['n'],'| recompute in_grid',int(refcnt[:40].sum()),'outside',int(refcnt[40]),
      '| formula vs stored cells_d4 mismatches',int((myref!=ref['cells_d4']).sum()))
okc=True
for r in d['records']:
    k=r['record_key']; t=r['truth_vs_12353_val']
    z=np.load(os.path.join(ROOT,k,'part-0000.npz'))
    m=z['pass_dxy']==1
    c=cells_of(z['gen_pt'][m],z['gen_eta'][m],z['gen_charge'][m]); cnt=np.bincount(c,minlength=41)
    badm=[(x['cell'],x['N_model'],int(cnt[x['cell']])) for x in t['cells'] if x['N_model']!=int(cnt[x['cell']])]
    badr=[(x['cell'],x['N_truth'],int(refcnt[x['cell']])) for x in t['cells'] if x['N_truth']!=int(refcnt[x['cell']])]
    print(k,'n_model',t['n_model'],'cutB',r['n_rows_cut_b'],'equal',t['n_model']==r['n_rows_cut_b'],
          '| sumNmodel',sum(x['N_model'] for x in t['cells']),'in_grid',r['truth_stats']['cells_d4']['n_in_grid'],
          '| bad_subset',len(badm),'bad_ref',len(badr),'| n_truth',t['n_truth'])
    if badm or badr: okc=False; print('  BAD',badm[:3],badr[:3])
print('truth_vs_12353_val all-match:',okc)

print()
print('== d) seeds / params sha ==')
print('global seed',d['seed'],'sampling',d['sampling']['seed'],
      'b0_vs seeds',[r['b0_vs_truth']['seed'] for r in d['records']],
      'tv seeds',[r['truth_vs_12353_val']['seed'] for r in d['records']])
h=sha(r'D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_params_v1.json')
print('params.sha256',d['params']['sha256'])
print('actual params file sha256',h,'match',h==d['params']['sha256']==d['reference']['params_sha256'])
