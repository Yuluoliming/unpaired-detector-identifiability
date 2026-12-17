import json
from pathlib import Path
s=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'))
rows=s['rows']; gated=[]
for r in rows:
    f=r['sigma_sim_fit_MeV']; so=r['sigma_sim_soft_MeV']
    r['sim_gate_pass']= bool(f >= 0.6*so)
    if not r['sim_gate_pass']: gated.append(r)
soft_ok=sum(1 for r in rows if abs(r['ratio_soft_fit']-1)<=0.10)
hist_ok=sum(1 for r in rows if abs(r['ratio_fit_fit']-1)<=0.10)
soft_ok_g=sum(1 for r in rows if r['sim_gate_pass'] and abs(r['ratio_soft_fit']-1)<=0.10)
hist_ok_g=sum(1 for r in rows if r['sim_gate_pass'] and abs(r['ratio_fit_fit']-1)<=0.10)
out={'gate':'fit width on simulated side >= 0.6 * soft-core width on simulated side',
     'rationale':'a histogram fit that collapses below 0.6 of the known soft-core width is a fit failure, not a model width',
     'n_cells':len(rows),'n_gated':len(gated),
     'gated':[{'region':r['region'],'ieta':r['ieta'],'ipt':r['ipt'],
               'sigma_sim_fit_MeV':r['sigma_sim_fit_MeV'],
               'sigma_sim_soft_MeV':r['sigma_sim_soft_MeV'],
               'sim_fit_over_soft':r['sigma_sim_fit_MeV']/r['sigma_sim_soft_MeV']} for r in gated],
     'closure_soft_fit':{'all':[soft_ok,len(rows)],'gated':[soft_ok_g,len(rows)-len(gated)]},
     'closure_hist_fit':{'all':[hist_ok,len(rows)],'gated':[hist_ok_g,len(rows)-len(gated)]},
     'note':'applied to the simulated side only; data-side widths are fixed anchor fits; no closure result is removed from the histogram arm because the gated cell already fails there'}
Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_sim_gate.json').write_text(json.dumps(out,indent=1,allow_nan=False),encoding='utf-8')
print(json.dumps(out,indent=1))
