
import json, sys, math
import numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d1 = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json'))
dm = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json'))
dd = json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json'))

def linfit(x, y, err):
    w = 1.0/np.asarray(err,float)**2
    X = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x)])
    XtW = X.T*w
    cov = np.linalg.inv(XtW@X)
    p = cov@(XtW@y)
    model = X@p
    chi2 = float(np.sum(w*(y-model)**2))
    a0,a1,a2 = (float(v) for v in p)
    c11,c22,c12 = float(cov[1,1]),float(cov[2,2]),float(cov[1,2])
    A = float(np.hypot(a1,a2))
    g = np.array([a1/A, a2/A]); A_err = float(np.sqrt(g@cov[1:,1:]@g))
    gph = np.array([a2/A**2, -a1/A**2]); ph_err = float(np.sqrt(gph@cov[1:,1:]@gph))
    phase = float(np.arctan2(-a2,a1))
    return dict(a0=a0,a1=a1,a2=a2,A=A,A_err=A_err,phase=phase,phase_err=ph_err,chi2=chi2,ndf=len(x)-3,chi2_ndf=chi2/(len(x)-3))

def recompute(bins, cat, role):
    out={}
    for b in bins:
        if b['category']!=cat or b['role']!=role: continue
        if not b.get('converged'): continue
        out.setdefault(b['eta_idx'],[]).append(b)
    res={}
    for e,bs in out.items():
        bs=sorted(bs,key=lambda b:b['phi_idx'])
        x=np.array([0.5*(b['phi_lo']+b['phi_hi']) for b in bs])
        y=np.array([b['dmm'] for b in bs]); err=np.array([b['dmm_err'] for b in bs])
        res[e]=linfit(x,y,err)
        res[e]['n']=len(bs)
    return res

print('--- MC recompute vs stored')
amp={ (r['group'],r['role'],r['eta_idx']):r for r in d1['amplitude_by_eta'] }
allok=True
for role,cat in (('plus','a'),('minus','b')):
    rec=recompute(dm['bins'],cat,role)
    for e in sorted(rec):
        r=rec[e]; s=amp[('z_mc',role,e)]; sa=d1['shape_a_b']['z_mc'][role][str(e)]
        da=r['A']-s['A']
        print('%s eta%d n=%d A_rec=%.12e A_amp=%.12e dA=%.2e rel=%.2e A_err %.3e/%.3e phase %.6f/%.6f chi2ndf %.6f/%.6f | shapeA %.12e' % (
            role,e,r['n'],r['A'],s['A'],da,da/s['A'],r['A_err'],s['A_err'],r['phase'],s['phase'],r['chi2_ndf'],s['chi2_ndf'],sa['A']))
        allok &= abs(da) <= 1e-15*max(1,abs(s['A']))
print('MC all match:',allok)
print('--- DATA recompute vs stored')
allokd=True
for role,cat in (('plus','a'),('minus','b')):
    rec=recompute(dd['bins']['z'],cat,role)
    for e in sorted(rec):
        r=rec[e]; s=amp[('z',role,e)]
        da=r['A']-s['A']
        print('%s eta%d n=%d A_rec=%.12e A_amp=%.12e dA=%.2e rel=%.2e' % (role,e,r['n'],r['A'],s['A'],da,da/s['A']))
        allokd &= abs(da) <= 1e-15*max(1,abs(s['A']))
print('DATA all match:',allokd)

print('--- dmm_mc bug')
deltas=d1['z_bin_by_bin_data_minus_mc']
# index mc bins by cat,role,eta,phi
mc_idx={(b['category'],b['role'],b['eta_idx'],b['phi_idx']):b for b in dm['bins']}
maxdiff_eta3=0.0; maxdiff_other=0.0; n=0; n_eta3=0; n_bad=0
for d in deltas:
    key3=(d['category'],d['role'],3,d['phi_idx'])
    b3=mc_idx.get(key3)
    dd3=abs(d['dmm_mc']-b3['dmm']) if b3 else float('nan')
    maxdiff_eta3=max(maxdiff_eta3,dd3)
    if d['eta_idx']==3: n_eta3+=1
    else:
        bb=mc_idx.get((d['category'],d['role'],d['eta_idx'],d['phi_idx']))
        maxdiff_other=max(maxdiff_other,abs(d['dmm_mc']-bb['dmm']))
    n+=1
print('n deltas',n,'max|dmm_mc - eta3 mc|',maxdiff_eta3,'max|dmm_mc - own eta mc|',maxdiff_other)
# per role sequences of 12 for eta0..3 identical?
for role in ('plus','minus'):
    seqs={}
    for e in range(4):
        rows=[d for d in deltas if d['role']==role and d['eta_idx']==e]
        rows=sorted(rows,key=lambda d:d['phi_idx'])
        seqs[e]=[d['dmm_mc'] for d in rows]
    print(role,'seq equal eta0=eta1=eta2=eta3?', all(np.allclose(seqs[0],seqs[e]) for e in (1,2,3)))
# corrected pull stats
pulls_bug=[]; pulls_fix=[]; diffs_fix=[]; diffs_bug=[]
for d in deltas:
    bb=mc_idx[(d['category'],d['role'],d['eta_idx'],d['phi_idx'])]
    e=float(np.hypot(d['dmm_data_err'],bb['dmm_err']))
    dfix=d['dmm_data']-bb['dmm']
    pulls_fix.append(dfix/e); diffs_fix.append(dfix)
    pulls_bug.append(d['pull']); diffs_bug.append(d['diff'])
pulls_bug=np.array(pulls_bug); pulls_fix=np.array(pulls_fix)
print('bug pull rms %.6f mean %.6f max|diff| %.6e | corrected rms %.6f mean %.6f max|diff| %.6e' % (
    np.sqrt(np.mean(pulls_bug**2)),np.mean(pulls_bug),max(abs(x) for x in diffs_bug),
    np.sqrt(np.mean(pulls_fix**2)),np.mean(pulls_fix),max(abs(x) for x in diffs_fix)))
# max corrected diff location
k=int(np.argmax(np.abs(diffs_fix)))
print('corrected max diff row:', {kk:deltas[k][kk] for kk in ('category','role','eta_idx','phi_idx')}, diffs_fix[k])
# n rows changed
nch=sum(1 for a,b in zip(diffs_bug,diffs_fix) if abs(a-b)>1e-12)
print('rows where diff changes >1e-12:',nch,'/96')

print('--- ratios')
for role in ('plus','minus'):
    for e in range(4):
        s=amp[('z_mc',role,e)]; sd=amp[('z',role,e)]
        print(role,e,'MC %.6e DATA %.6e ratio %.6f' % (s['A'],sd['A'],s['A']/sd['A']))
ratios=[amp[('z_mc',r,e)]['A']/amp[('z',r,e)]['A'] for r in ('plus','minus') for e in range(4)]
print('all ratios',ratios,'min',min(ratios),'max',max(ratios))
fw=[amp[('z_mc',r,e)]['A']/amp[('z',r,e)]['A'] for r in ('plus','minus') for e in (0,3)]
print('forward ratios',fw,'min',min(fw),'max',max(fw),'mean',np.mean(fw))
print('data forward A range', min(amp[('z',r,e)]['A'] for r in ('plus','minus') for e in (0,3)), max(amp[('z',r,e)]['A'] for r in ('plus','minus') for e in (0,3)))
print('mc forward A range', min(amp[('z_mc',r,e)]['A'] for r in ('plus','minus') for e in (0,3)), max(amp[('z_mc',r,e)]['A'] for r in ('plus','minus') for e in (0,3)))
print('range ratio bounds', min(amp[('z_mc',r,e)]['A'] for r in ('plus','minus') for e in (0,3))/max(amp[('z',r,e)]['A'] for r in ('plus','minus') for e in (0,3)), max(amp[('z_mc',r,e)]['A'] for r in ('plus','minus') for e in (0,3))/min(amp[('z',r,e)]['A'] for r in ('plus','minus') for e in (0,3)))
