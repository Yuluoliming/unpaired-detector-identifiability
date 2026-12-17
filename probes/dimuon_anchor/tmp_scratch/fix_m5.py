import yaml,shutil
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
shutil.copyfile(p,p+'.bak_m5')
d=yaml.safe_load(open(p,encoding='utf-8')); Q=d['quantities']; O=d['occurrences']

# M4.3 median
Q['bootstrap_median']={'category':'result','description':'median of the six-seed bootstrap distribution of the two-sigma pass count',
 'source':{'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_covariance.json','path':['bootstrap_2sigma_count','median']}}
n=0
for o in O:
    if o['quantity']=='two_sigma_pass_seed' and 'puts that count at' in o.get('anchor',''):
        o['quantity']='bootstrap_median'; n+=1
print('repointed median',n)

# M4.6 derived low/high: remove stale unsourced source
for k in ('z_position_gain_low','z_position_gain_high'):
    Q[k].pop('source',None); Q[k].pop('reason',None)

# M5 merge duplicate slope
Q['train12_slope']['description']='slope of log(closure fit-estimator width / model soft width) on the 12 training cells; the closure estimator is the histogram fit'
n=0
for o in O:
    if o['quantity']=='train_hist_slope':
        o['quantity']='train12_slope'; n+=1
print('repointed slope',n)
del Q['train_hist_slope']
Q['closure_soft_pass']['description']='closure passes when the model uses the soft-core width and the data use the fit estimator (soft model against fit data)'

yaml.safe_dump(d,open(p,'w',encoding='utf-8'),sort_keys=False,allow_unicode=True,width=1000)
print('quantities',len(Q),'occurrences',len(O))
