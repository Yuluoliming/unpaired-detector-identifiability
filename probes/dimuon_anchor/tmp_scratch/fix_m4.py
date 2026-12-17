import yaml, shutil, sys
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
shutil.copyfile(p,p+'.bak_m4')
d=yaml.safe_load(open(p,encoding='utf-8'))
Q=d['quantities']; O=d['occurrences']

def setq(k, **kw):
    q=Q.setdefault(k,{})
    for a,b in kw.items():
        if b is None: q.pop(a,None)
        else: q[a]=b

def srckind(k, kind, **kw):
    s={'kind':kind}; s.update(kw); Q[k]['source']=s

# M4.1 flat selection ratios
setq('flat_best4_abs1pct', category='result', description='best four-cell subset worst-direction sigma at theta0 under a hypothetical flat 1 percent per-cell error, analytic response')
srckind('flat_best4_abs1pct','json',file='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',path=['selection','analytic_theta0|abs1pct|k4','best'])
setq('flat_median4_abs1pct', category='result', description='median four-cell subset worst-direction sigma at theta0 under a hypothetical flat 1 percent per-cell error, analytic response')
srckind('flat_median4_abs1pct','json',file='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',path=['selection','analytic_theta0|abs1pct|k4','median'])
setq('flat_floor_abs1pct', category='result', description='19-cell all-cell worst-direction sigma under a hypothetical flat 1 percent per-cell error, analytic response; denominator of the subset ratios')
srckind('flat_floor_abs1pct','json',file='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json',path=['all20','analytic_theta0','abs1pct_worst_dir'])
setq('flat_best4_over_floor', category='derived', expr='q["flat_best4_abs1pct"]/q["flat_floor_abs1pct"]', description='best four-cell subset over 19-cell floor under a hypothetical flat 1% per-cell error, analytic response at theta0')
setq('flat_median4_over_floor', category='derived', expr='q["flat_median4_abs1pct"]/q["flat_floor_abs1pct"]', description='median four-cell subset over 19-cell floor under a hypothetical flat 1% per-cell error, analytic response at theta0')

# M4.3 bootstrap interval/range
for k,key,desc in [
 ('bootstrap_interval_low','q16','lower end of the 16-84% bootstrap interval on the two-sigma pass count'),
 ('bootstrap_interval_high','q84','upper end of the 16-84% bootstrap interval on the two-sigma pass count'),
 ('bootstrap_range_low','min','minimum two-sigma pass count over the six seed maps'),
 ('bootstrap_range_high','max','maximum two-sigma pass count over the six seed maps')]:
    setq(k, description=desc)
    srckind(k,'json',file='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_covariance.json',path=['bootstrap_2sigma_count',key])

# M4.4 Z reweight bound: measured max abs shift
setq('z_reweight_bound_pct', category='result', description='largest fitted Z width change under single-muon pT reweighting, percent (absolute)')
srckind('z_reweight_bound_pct','json',file='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json',path=['summary','max_abs_shift_percent'])

# M4.5 tolerance bounds from measured agreement
setq('numeric_agreement_tolerance_pct', category='derived',
     description='stated agreement tolerance of the per-event numeric Jacobian against the analytic values, percent; computed as the largest relative deviation among a0, sigma_eta and sigma_phi marginals',
     expr='max(abs(q["numeric_a0_marginal"]/q["a0_marginal"]-1.0), abs(q["numeric_eta_marginal"]/q["s_eta_marginal"]-1.0), abs(q["numeric_phi_marginal"]/q["s_phi_marginal"]-1.0))*100.0')
Q['numeric_agreement_tolerance_pct'].pop('source',None); Q['numeric_agreement_tolerance_pct'].pop('reason',None)
setq('agreement_tolerance_pct', category='derived',
     description='stated agreement tolerance of the numeric Jacobian eigen-directions, percent; computed as the largest relative deviation among the three agreeing directions (weakest, second-strongest, strongest)',
     expr='max(abs(q["numeric_eig_weakest"]/q["analytic_eig_weakest"]-1.0), abs(q["numeric_eig_a0"]/q["analytic_eig_a0"]-1.0), abs(q["numeric_eig_b"]/q["analytic_eig_b"]-1.0))*100.0')
Q['agreement_tolerance_pct'].pop('source',None); Q['agreement_tolerance_pct'].pop('reason',None)

# eigen value quantities for agreement tolerance
for k,srcfile,path,desc in [
 ('analytic_eig_weakest','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_fisher_analytic.json',['eig_sigma_theta0',0],'analytic weakest-direction sigma at theta0, units of theta0'),
 ('analytic_eig_a0','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_fisher_analytic.json',['eig_sigma_theta0',2],'analytic second-strongest-direction sigma at theta0, units of theta0'),
 ('analytic_eig_b','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_fisher_analytic.json',['eig_sigma_theta0',3],'analytic strongest-direction sigma at theta0, units of theta0'),
 ('numeric_eig_weakest','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_fisher_analytic.json',['numeric_overlay','eig_sigma_theta0',0],'numeric weakest-direction sigma at theta0, units of theta0'),
 ('numeric_eig_a0','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_fisher_analytic.json',['numeric_overlay','eig_sigma_theta0',2],'numeric second-strongest-direction sigma at theta0, units of theta0'),
 ('numeric_eig_b','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fig_fisher_analytic.json',['numeric_overlay','eig_sigma_theta0',3],'numeric strongest-direction sigma at theta0, units of theta0')]:
    setq(k, category='result', description=desc)
    srckind(k,'json',file=srcfile,path=path)

# M4.7 five-check gate: not an artifact
setq('five_check_gate', category='structural', description='five-check reproducibility gate; protocol label, existence not independently verified')
Q['five_check_gate'].pop('source',None); Q['five_check_gate'].pop('reason',None)

# M4.6 position arm paired gains vs the recorded 21/18/21 no-Z set
setq('noz_position_pass_0', category='result', description='no-Z closure passes for position-arm comparison, first seed (v26 delivered)')
srckind('noz_position_pass_0','json',file='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json',path=['overall_primary','n_pass'])
setq('noz_position_pass_1', category='result', description='no-Z closure passes for position-arm comparison, second seed (v29 seed 1)')
srckind('noz_position_pass_1','json',file='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed1/hist_validation.json',path=['overall_primary','n_pass'])
setq('noz_position_pass_2', category='result', description='no-Z closure passes for position-arm comparison, third seed (v29 seed 2)')
srckind('noz_position_pass_2','json',file='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_seed2/hist_validation.json',path=['overall_primary','n_pass'])
for i in range(3):
    k='z_position_gain_%d'%i
    Q[k]={'category':'derived','description':'position-arm gain in closure slices, seed %d; pairing follows the 24/23/22 vs 21/18/21 row in docs/CURRENT_VALUES.md'%i,
          'expr':'q["z_prior_seed_pass_%d"]-q["noz_position_pass_%d"]'%(i,i)}
setq('z_position_gain_low', category='derived', description='smallest position-arm gain over the three paired seeds, slices',
     expr='min(q["z_position_gain_0"], q["z_position_gain_1"], q["z_position_gain_2"])')
setq('z_position_gain_high', category='derived', description='largest position-arm gain over the three paired seeds, slices',
     expr='max(q["z_position_gain_0"], q["z_position_gain_1"], q["z_position_gain_2"])')

# occurrence round modes
changed=0
for o in O:
    qn=o['quantity']
    if qn in ('numeric_agreement_tolerance_pct','agreement_tolerance_pct','z_reweight_bound_pct'):
        o['round']='le'
        o['reason']='quoted value is an upper bound; the measured agreement or shift must not exceed it'
        changed+=1
print('round modes set',changed)
yaml.safe_dump(d,open(p,'w',encoding='utf-8'),sort_keys=False,allow_unicode=True,width=1000)
print('quantities',len(Q),'occurrences',len(O))
