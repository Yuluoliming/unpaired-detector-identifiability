# -*- coding: utf-8 -*-
"""Table, extra combinations, bounds, predictions and figure from quadratic_background.json (probe; exploratory)."""
import json, os, sys
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE),"2026-12-09_global_track_rule","interp"))
import gi_fit as G
HF=G.HF
r=json.load(open(os.path.join(HERE,'quadratic_background.json')))
DB,SB=(-50,50),(0.6,1.6)
def bnd(x):
    o=[]
    if min(x['delta1e4']-DB[0],DB[1]-x['delta1e4'])<0.5:o.append('delta')
    if min(x['s']-SB[0],SB[1]-x['s'])<0.01:o.append('s')
    return o
out={"label":"probe; exploratory; one implementation","bounds":{},"extra":{},"table":{}}
for n,c in r['configurations'].items():
    out['bounds'][n]={k:{"line":bnd(c['line_cells'][k]),"quad":bnd(c['quad_cells'][k])} for k in c['line_cells'] if bnd(c['line_cells'][k]) or bnd(c['quad_cells'][k])}
    for sn,v in c['combined'].items():
        out['table'][n+" :: "+sn]={"cells":v['line']['cells'],"line_delta":[v['line']['delta1e4']['mean'],v['line']['delta1e4']['err']],"quad_delta":[v['quad']['delta1e4']['mean'],v['quad']['delta1e4']['err']],
          "line_s":[v['line']['s']['mean'],v['line']['s']['err']],"quad_s":[v['quad']['s']['mean'],v['quad']['s']['err']],"shift_delta":v['shift_delta1e4'],"shift_s":v['shift_s'],
          "d_closure_chi2":v['d_closure_chi2'],"d_fixed_chi2":v['d_fixed_chi2'],"err_ratio_s":v['err_ratio_s'],"err_ratio_delta":v['err_ratio_delta']}
# psi(2S): the straight line over all eight and over the seven of the stored set; the quadratic fit cannot be combined over 17, 18 (error nan, s at bound)
c=r['configurations']['psi2S|rule, SS all']; lc=c['line_cells']
for nm,ks in (("line_all_eight",["2","3","7","8","12","13","17","18"]),("line_stored_set_seven",["2","3","7","8","12","13","18"])):
    d=HF.combine([lc[k]['delta1e4'] for k in ks],[lc[k]['err_delta1e4'] for k in ks]); s=HF.combine([lc[k]['s'] for k in ks],[lc[k]['err_s'] for k in ks])
    out['extra'][nm]={"cells":ks,"delta":d,"s":s,"sum_closure_chi2":sum(lc[k]['chi2'] for k in ks)}
out['extra']['note']="quadratic fit: cells 17 and 18 end at the s bound 1.6 with no error; the quadratic fit cannot be combined over eight (or seven) cells"
# predictions
T=out['table']; U=T['Ups|glob, SS all|weighted, reference N :: stored_excluded_plus_quad_bound']
P=T['psi2S|rule, SS all :: judged_cells_2_3_7_8_12_13']; J=T['Jpsi|rule, SS all :: stored_excluded_plus_quad_bound']
pb={}
pb['PB1']={"hit":bool(0.20<=U['shift_delta']<=0.55 and 0.012<=U['shift_s']<=0.035),"delta":U['shift_delta'],"s":U['shift_s']}
pb['PB2']={"hit":bool(abs(P['shift_delta'])<0.40 and -0.020<=P['shift_s']<=0.040),"delta":P['shift_delta'],"s":P['shift_s']}
pb['PB3']={"hit":bool(abs(J['shift_delta'])<0.10 and abs(J['shift_s'])<0.005),"delta":J['shift_delta'],"s":J['shift_s']}
pb['PB4']={"hit":bool(U['d_closure_chi2']<-16 and P['d_closure_chi2']>-12),"ups_dchi2_closure":U['d_closure_chi2'],"ups_dchi2_fixed":U['d_fixed_chi2'],"psi2s_dchi2_closure":P['d_closure_chi2'],"psi2s_dchi2_fixed":P['d_fixed_chi2'],
  "note":"judged on the closure chi2 (delta, s free, frozen variance); fixed-fit chi2 also given"}
pb['PB5']={"hit":bool(1.2<=U['err_ratio_s']<=2.5 and 1.2<=P['err_ratio_s']<=2.5),"ups_ratio":U['err_ratio_s'],"psi2s_ratio":P['err_ratio_s']}
out['predictions']=pb
json.dump(out,open(os.path.join(HERE,'quadratic_background_summary.json'),'w'),indent=1,default=float)
print(json.dumps(pb,indent=1,default=float)); print(json.dumps(out['extra'],default=float)); print(json.dumps(out['bounds'],default=float))
for k,v in T.items(): print(k,v['cells'],"d=%+.3f s=%+.4f | line %+.2f+-%.2f %.4f+-%.4f | quad %+.2f+-%.2f %.4f+-%.4f | dchi2 %+.1f (fixed %+.1f)"%(v['shift_delta'],v['shift_s'],*v['line_delta'],*v['line_s'],*v['quad_delta'],*v['quad_s'],v['d_closure_chi2'],v['d_fixed_chi2']))
# figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fd=os.path.join(os.path.dirname(os.path.dirname(HERE)),'figures','2026-12-09_spectrum_fit_background_shape'); os.makedirs(fd,exist_ok=True)
conf=[("psi2S|rule, SS all","psi(2S)\n(cells 2-13)","judged_cells_2_3_7_8_12_13"),("Ups|glob, SS all|weighted, reference N","Upsilon\nglob, SS all","stored_excluded_plus_quad_bound"),
 ("Ups|glob|weighted, reference N","Upsilon\nglob","stored_excluded_plus_quad_bound"),("Jpsi|rule, SS all","J/psi","stored_excluded_plus_quad_bound"),("Z|glob, SS all","Z","stored_excluded_plus_quad_bound")]
fig,ax=plt.subplots(2,2,figsize=(13,8))
for i,(n,lab,sn) in enumerate(conf):
    v=T[n+" :: "+sn]
    for j,(key,a) in enumerate((("delta",ax[0,0]),("s",ax[0,1]))):
        a.errorbar(i-0.1,v['line_'+key][0],v['line_'+key][1],fmt='o',c='C0',label='straight line' if i==0 else None,capsize=3)
        a.errorbar(i+0.1,v['quad_'+key][0],v['quad_'+key][1],fmt='s',c='C3',label='quadratic' if i==0 else None,capsize=3)
for a,t in ((ax[0,0],'combined delta [1e-4]'),(ax[0,1],'combined s')):
    a.set_xticks(range(5)); a.set_xticklabels([c[1] for c in conf],fontsize=8); a.set_ylabel(t); a.legend(); a.grid(alpha=.3)
ax[0,1].axhline(1,c='gray',lw=.5)
for (n,lab,sn),col in zip(conf,['C0','C1','C2','C3','C4']):
    c=r['configurations'][n]; ks=[k for k in c['line_cells'] if k not in c['excluded_used']]
    xs=np.arange(len(ks))
    ax[1,0].plot(xs,[c['quad_cells'][k]['delta1e4']-c['line_cells'][k]['delta1e4'] for k in ks],'o-',c=col,label=lab.replace('\n',' '))
    ax[1,1].plot(xs,[c['quad_cells'][k]['s']-c['line_cells'][k]['s'] for k in ks],'o-',c=col)
ax[1,0].set_ylabel('per-cell shift of delta [1e-4]\n(quadratic - line)'); ax[1,1].set_ylabel('per-cell shift of s (quadratic - line)')
for a in ax[1]: a.set_xlabel('cell index in the combination (excluded cells omitted)'); a.axhline(0,c='gray',lw=.5); a.grid(alpha=.3)
ax[1,0].legend(fontsize=7)
fig.suptitle('Background factor k0+k1 x versus k0+k1 x+k2 x^2: spectrum-fit delta and s (probe; exploratory)')
fig.tight_layout(); fig.savefig(os.path.join(fd,'quadratic_background.png'),dpi=130)
