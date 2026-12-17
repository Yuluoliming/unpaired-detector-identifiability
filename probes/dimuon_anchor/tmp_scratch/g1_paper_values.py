"""Assemble the G1 paper-facing numbers from the matched benchmark (Round 6)."""
import json, math, numpy as np
from pathlib import Path
ROOT=Path('.').resolve()
proto=json.loads((ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/protocol_matched_benchmark.json').read_text())
ser=json.loads((ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json').read_text())
net={(r['region'],r['ieta'],r['ipt']):r for r in ser['rows']}
BAND=0.10
def flip_sign_stats(p):
    """family-minus-network -> network-minus-family, reversing the CI."""
    ci=p['ci95']
    return {'median':-p['median'],'ci95':[-ci[1],-ci[0]]}
so=proto['paired']['soft_fit']['per_seed'][3]
hi=proto['paired']['hist_fit']['per_seed'][4]
# fraction of bootstrap resamples in which the network has the smaller mean log^2
rows=proto['soft']['representative_cells']
fam={(r['region'],r['ieta'],r['ipt']):r['soft_fit'] for r in rows}
common=[k for k in fam if k in net]
fl=np.abs(np.log(np.array([fam[k] for k in common]))); nl=np.abs(np.log(np.array([net[k]['ratio_soft_fit'] for k in common])))
dm=fl**2-nl**2
rng=np.random.default_rng(20261106)
frac=[np.mean(dm[rng.integers(0,len(dm),len(dm))]>0) for _ in range(4000)]
# continuous histogram comparison quoted by the manuscript: the network is
# scored with the delivered histogram estimator (q8 per-cell values), the family
# with the new matched-protocol histogram fit.
q8=json.loads((ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q8_primary_endpoint.json').read_text())
q8c={(c['region'],c['ieta'],c['ipt']):c for c in q8['cells']}
rows=proto['hist']['representative_cells']
fam={ (r['region'],r['ieta'],r['ipt']):r['hist_fit'] for r in rows }
common=[k for k in fam if k in q8c]
fl=np.abs(np.log(np.array([fam[k] for k in common])))
nl=np.array([q8c[k]['neu_abs_log'] for k in common])
delta=nl**2-fl**2
rng=np.random.default_rng(20261031)
bci=[float(np.mean(delta[rng.integers(0,len(delta),len(delta))])) for _ in range(4000)]
rng=np.random.default_rng(20261031)
perm=np.array([(rng.choice([-1.,1.],size=len(delta))*delta).mean() for _ in range(20000)])
p=float((np.abs(perm)>=abs(delta.mean())).mean())
ratio=float(np.mean(nl**2)/np.mean(fl**2))
hist_cont={'mean_log_sq_network_minus_family':float(delta.mean()),
           'mean_log_sq_ci95_network_minus_family':[float(x) for x in np.percentile(bci,[2.5,97.5])],
           'mean_sq_log_family':float(np.mean(fl**2)),'mean_sq_log_network':float(np.mean(nl**2)),
           'n_cells':len(common),'family_hist_row':proto['table1_family']['hist'],
           'network_hist_source':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q8_primary_endpoint.json cells neu_abs_log'}
out={
 'description':'Paper-facing numbers for the common-cell matched benchmark (Round 6 G1). Paired differences are network minus family, matching the manuscript signs.',
 'sources':['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/protocol_matched_benchmark.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json'],
 'table1_family':proto['table1_family'],
 'table1_network':proto['table1_network'],
 'paired_soft':{
   'n_cells':so['n_cells'],
   'delta_pass_network_minus_family':-so['delta_pass_fraction_family_minus_network']['median'],
   'delta_pass_ci95_network_minus_family':[-so['delta_pass_fraction_family_minus_network']['ci95'][1],-so['delta_pass_fraction_family_minus_network']['ci95'][0]],
   'delta_mean_log_sq_network_minus_family':-so['delta_mean_log_sq_family_minus_network']['median'],
   'delta_mean_log_sq_ci95_network_minus_family':[-so['delta_mean_log_sq_family_minus_network']['ci95'][1],-so['delta_mean_log_sq_family_minus_network']['ci95'][0]],
   'fraction_network_better':float(100.0*np.mean(frac)),
   'discordant_family_only':so['discordant_family_only'],
   'discordant_network_only':so['discordant_network_only'],
   'mcnemar_p':so['mcnemar_p']},
 'hist_continuous':hist_cont,
 'paired_hist':{
   'n_cells':hi['n_cells'],
   'delta_pass_network_minus_family':-hi['delta_pass_fraction_family_minus_network']['median'],
   'delta_pass_ci95_network_minus_family':[-hi['delta_pass_fraction_family_minus_network']['ci95'][1],-hi['delta_pass_fraction_family_minus_network']['ci95'][0]],
   'delta_mean_log_sq_network_minus_family':-hi['delta_mean_log_sq_family_minus_network']['median'],
   'delta_mean_log_sq_ci95_network_minus_family':[-hi['delta_mean_log_sq_family_minus_network']['ci95'][1],-hi['delta_mean_log_sq_family_minus_network']['ci95'][0]],
   'discordant_family_only':hi['discordant_family_only'],
   'discordant_network_only':hi['discordant_network_only'],
   'mcnemar_p':hi['mcnemar_p']},
 'family_advantage_ratio':round(ratio,4),
 'family_advantage_ratio_raw':ratio,
 'sign_flip_p':round(p,4),
 'sign_flip_p_raw':p,
 'family_train_residual_pct':float(proto['training_residual']['family_median_pct']),
 'network_train_residual_pct':0.47,
 'protocol':{'soft_representative_seed':14,'hist_representative_seed':15,'band':BAND,
             'bootstrap_draws':4000,'bootstrap_seed':20261106,'mean_ci_bootstrap_seed':20261031,
             'fraction_bootstrap_seed':20261106,'sign_flip_permutations':20000,
             'delta_sign':'network minus family'},
}
(ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
print(json.dumps(out,indent=1)[:6000])