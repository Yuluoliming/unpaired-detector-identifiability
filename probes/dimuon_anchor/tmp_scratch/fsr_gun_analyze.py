import json, numpy as np, pandas as pd, hashlib, pathlib
csv=pathlib.Path(r"D:\otus_program_data\dimuon_anchor\fsr_qed_generator_samples\fsr_gun_full.csv")
d=pd.read_csv(csv)
rng=np.random.default_rng(20261108)
def q(a,p): return float(np.percentile(a,p))
def boot_p5(a,n=1000):
    out=np.empty(n)
    for i in range(n):
        s=a[rng.integers(0,len(a),len(a))]
        out[i]=np.percentile(s,5)
    return float(np.percentile(out,2.5)), float(np.percentile(out,97.5))
rows=[]
for (src,pt),g in d.groupby(['source','pt_in'],sort=True):
    x=np.r_[g.x1.values,g.x2.values]
    # event-level bootstrap on the two-muon mean? p5 over muons, resample events
    lo,hi=boot_p5(x)
    per_event=g[['x1','x2']].values
    lo_e=np.empty(500); 
    for i in range(500):
        idx=rng.integers(0,len(per_event),len(per_event))
        s=per_event[idx].reshape(-1)
        lo_e[i]=np.percentile(s,5)
    rows.append(dict(source=src,pt_in=float(pt),n_events=int(len(g)),
        p1=q(x,1),p5=q(x,5),p50=q(x,50),p95=q(x,95),
        frac_below_0p9=float((x<0.9).mean()),mean_ngamma=float(g.n_gamma.mean()),
        mean_egamma=float(g.e_gamma.mean()),p5_ci_muon=[lo,hi],
        p5_ci_event=[float(np.percentile(lo_e,2.5)),float(np.percentile(lo_e,97.5))]))
out=dict(input=str(csv),size_bytes=csv.stat().st_size,
         sha256=hashlib.sha256(csv.read_bytes()).hexdigest(),
         n_events=int(len(d)),n_muons=int(2*len(d)),
         x_definition='|p_post|/|p_pre| in the onium rest frame (same as zprior_v3_qed.cc)',
         gun='Pythia 8.318, ProcessLevel:all=off, HadronLevel:QED=on, one onium at y=0, 200000 decays per point',
         rows=rows)
(pathlib.Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_gun_check.json')).write_text(json.dumps(out,indent=1),encoding='utf-8')
print(json.dumps(out,indent=1)[:4000])
