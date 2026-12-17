"""Add G1 number-map quantities and occurrences (Round 6)."""
import json, sys
from pathlib import Path
import yaml

ROOT=Path('.').resolve()
sys.path.insert(0,str(ROOT/'code'/'tools'))
import check_paper_numbers as cpn
MAP=ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
spec=yaml.safe_load(MAP.read_text(encoding='utf-8'))
qs=spec['quantities']
occ=spec['occurrences']
G='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json'

def qset(name, **kw):
    d=qs.get(name,{})
    d.update(kw)
    qs[name]=d

# definitions
qset('family_soft_median',category='result',
     description='family median absolute log ratio, soft-core estimator, matched-protocol representative seed',
     source={'kind':'json','file':G,'path':['table1_family','soft','median_abs_log']})
qset('family_mean_log_sq',category='result',
     description='family mean squared log ratio, soft-core estimator, matched-protocol representative seed',
     source={'kind':'json','file':G,'path':['table1_family','soft','mean_log_sq']})
qset('family_hist_pass',category='result',
     description='held-out slices passed by the family under the histogram estimator, matched protocol',
     source={'kind':'json','file':G,'path':['table1_family','hist','pass']})
qset('family_hist_median',category='result',
     description='family histogram-estimator median absolute log ratio, matched protocol',
     source={'kind':'json','file':G,'path':['table1_family','hist','median_abs_log']})
qset('family_hist_mean',category='result',
     description='family histogram-estimator mean squared log ratio, matched protocol',
     source={'kind':'json','file':G,'path':['table1_family','hist','mean_log_sq']})
qset('paired_pass_ci_low',category='result',
     description='95% paired pass-fraction difference interval, soft estimator, matched protocol (network minus family)',
     source={'kind':'json','file':G,'path':['paired_soft','delta_pass_ci95_network_minus_family',0]})
qset('paired_pass_ci_high',category='result',
     description='95% paired pass-fraction difference interval, soft estimator, matched protocol (network minus family)',
     source={'kind':'json','file':G,'path':['paired_soft','delta_pass_ci95_network_minus_family',1]})
qset('paired_mean_diff',category='result',
     description='paired mean-log-squared difference network minus family under the soft estimator, matched-protocol bootstrap median',
     source={'kind':'json','file':G,'path':['paired_soft','delta_mean_log_sq_network_minus_family']})
qset('paired_mean_ci_low',category='result',
     description='95% paired mean-log-squared difference interval, soft estimator, matched protocol',
     source={'kind':'json','file':G,'path':['paired_soft','delta_mean_log_sq_ci95_network_minus_family',0]})
qset('paired_mean_ci_high',category='result',
     description='95% paired mean-log-squared difference interval, soft estimator, matched protocol',
     source={'kind':'json','file':G,'path':['paired_soft','delta_mean_log_sq_ci95_network_minus_family',1]})
qset('paired_fraction_neural_better',category='result',
     description='fraction of paired bootstrap resamples in which the network has the lower mean squared log ratio, soft estimator, percent',
     source={'kind':'json','file':G,'path':['paired_soft','fraction_network_better']})
qs['paired_fraction_neural_better'].pop('expr',None)
qset('family_only',category='result',
     description='discordant cells passed by the family but not the network, soft estimator, matched protocol',
     source={'kind':'json','file':G,'path':['paired_soft','discordant_family_only']})
qset('network_only',category='result',
     description='discordant cells passed by the network but not the family, soft estimator, matched protocol',
     source={'kind':'json','file':G,'path':['paired_soft','discordant_network_only']})
qset('family_advantage_ratio',category='result',
     description='network-to-family ratio of the mean squared log width residual, delivered histogram estimator versus matched-protocol family histogram row',
     source={'kind':'json','file':G,'path':['family_advantage_ratio']})
qs['family_advantage_ratio'].pop('expr',None)
qset('sign_flip_p',category='result',
     description='sign-flip permutation p-value for the network-minus-family mean squared log ratio, histogram comparison',
     source={'kind':'json','file':G,'path':['sign_flip_p']})
qset('paired_hist_pass_ci_low',category='result',
     description='95% paired pass-fraction difference interval, histogram estimator, matched protocol (network minus family)',
     source={'kind':'json','file':G,'path':['paired_hist','delta_pass_ci95_network_minus_family',0]})
qset('paired_hist_pass_ci_high',category='result',
     description='95% paired pass-fraction difference interval, histogram estimator, matched protocol (network minus family)',
     source={'kind':'json','file':G,'path':['paired_hist','delta_pass_ci95_network_minus_family',1]})
qset('hist_continuous_advantage',category='result',
     description='mean squared log ratio difference network minus family for the histogram comparison quoted in the text',
     source={'kind':'json','file':G,'path':['hist_continuous','mean_log_sq_network_minus_family']})
qset('hist_continuous_ci_low',category='result',
     description='lower 95% bootstrap bound of the histogram continuous-loss difference',
     source={'kind':'json','file':G,'path':['hist_continuous','mean_log_sq_ci95_network_minus_family',0]})
qset('hist_continuous_ci_high',category='result',
     description='upper 95% bootstrap bound of the histogram continuous-loss difference',
     source={'kind':'json','file':G,'path':['hist_continuous','mean_log_sq_ci95_network_minus_family',1]})
qset('w_mean_hinge_weight',category='input',
     description='weight of the mean-residual hinge in the delivered training loss',
     source={'kind':'json','file':'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_training_manifest.json','path':['config','w_mean']})
qset('hinge_threshold_a',category='input',
     description='allowed mean residual in coordinate a before the hinge turns on',
     source={'kind':'text','file':'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py','pattern':r'MEAN_LIMITS = \((0\.020), 0\.002, 0\.002\)','group':1,'unique':True})
qset('hinge_threshold_bc',category='input',
     description='allowed mean residual in coordinates b and c before the hinge turns on',
     source={'kind':'text','file':'C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py','pattern':r'MEAN_LIMITS = \(0\.020, (0\.002), 0\.002\)','group':1,'unique':True})
qset('sum_index_one',category='structural',description='lower summation index j=1 in the mean-residual hinge')
qset('hinge_relu_zero',category='structural',description='zero in the hinge definition (x)_+=max(x,0)')
qset('hinge_term_count',category='structural',description='mean-residual hinge sums over two components and three coordinates')

# drop the wrong network_only occurrence at the family-only number
occ=[o for o in occ if not (o.get('quantity')=='network_only' and o.get('text')=='4')]

C=cpn.Checker(MAP).collapsed

def make_anchor(p,t):
    for w in (40,60,80,110,150,200):
        a0,b0=max(0,p-w),min(len(C),p+len(t)+w)
        anc=C[a0:b0].strip()
        lead=len(C[a0:b0])-len(C[a0:b0].lstrip())
        rel=p-a0-lead
        if C.count(anc)!=1: continue
        nth,start=0,0
        while True:
            q=anc.find(t,start)
            if q<0 or q>rel: break
            nth+=1; start=q+1
        if anc.find(t,0)<0: continue
        q,start=-1,0
        for _ in range(nth):
            q=anc.find(t,start); start=q+1
        if q==rel: return anc,nth
    raise RuntimeError('no unique anchor for %r at %d'%(t,p))

def add(q,ctx,text,nth=0):
    cc=cpn.collapse(ctx)
    p0=C.find(cc)
    assert p0>=0 and C.count(cc)==1, ('ctx',ctx,C.count(cc))
    start=p0
    pos=-1
    for _ in range(nth+1):
        pos=C.find(text,start,p0+len(cc))
        assert pos>=0, ('token',text,ctx)
        start=pos+1
    anc,n=make_anchor(pos,text)
    occ.append({'quantity':q,'anchor':anc,'text':text,'nth':n,'round':'auto','section':'round6'})
    print('%-34s %-9s %s'%(q,text,anc[:90]))

# abstract / III A / training paragraph
add('res_family_train_pct',r'width residual $0.47\%$ against $4.5\%$','4.5')
add('res_family_train_pct',r'which misses the 12 training cells by a median $4.5\%$','4.5')
add('res_family_train_pct',r'while the family misses them by a median $4.5\%$','4.5')
# loss equation
add('w_mean_hinge_weight',r'W_\mu=1,\ W_{\rm mean}=200','200')
add('hinge_threshold_a',r'$l_a=0.020$ and $l_b=l_c=0.002$','0.020')
add('hinge_threshold_bc',r'$l_a=0.020$ and $l_b=l_c=0.002$','0.002')
add('sum_index_one',r'\sum_{j=1}^{2}','1')
add('hinge_relu_zero',r'$(x)_+=\max(x,0)$','0')
# Table I caption and Methods
add('n_train_anchors',r'The family uses the same 12 training cells','12')
add('threshold_min_count',r'reconstructed-kinematics binning and 1500-pair threshold','1500')
add('n_train_anchors',r'It is fitted on the same 12 training cells as the network','12')
add('threshold_min_count',r'and the same 1500-pair threshold','1500')
# Table I histogram row
add('family_hist_pass',r'Rochester-inspired family, histogram width & 5 & 14/20 (70\%)','14')
add('family_hist_pct',r'Rochester-inspired family, histogram width & 5 & 14/20 (70\%)','70')
add('family_hist_median',r'Rochester-inspired family, histogram width & 5 & 14/20 (70\%) & $0.0519$','0.0519')
add('family_hist_mean',r'Rochester-inspired family, histogram width & 5 & 14/20 (70\%) & $0.0519$ & $0.0119$','0.0119')
# soft row / paragraph
add('family_soft_median',r'15/20 held-out slices, median $|\log r|$ $0.0571$ against $0.0477$','0.0571')
add('family_mean_log_sq',r'$\log^2 r$ $0.0079$ against $0.0074$','0.0079')
add('paired_pass_ci_low',r'pass-fraction difference of $-0.05$ with $95\%$ interval $[-0.30,+0.20]$','-0.30')
add('paired_pass_ci_high',r'pass-fraction difference of $-0.05$ with $95\%$ interval $[-0.30,+0.20]$','+0.20')
add('paired_mean_diff',r'mean-$\log^2$ difference of $-0.00028$ with interval','-0.00028')
add('paired_mean_ci_low',r'$[-0.0082,+0.0067]$; the network is better in $49.8\%$','-0.0082')
add('paired_mean_ci_high',r'$[-0.0082,+0.0067]$; the network is better in $49.8\%$','+0.0067')
add('paired_fraction_neural_better',r'$[-0.0082,+0.0067]$; the network is better in $49.8\%$','49.8')
add('network_only',r'discordant pass counts (4 family-only, 3 network-only)','3')
add('family_only',r'discordant pass counts (4 family-only, 3 network-only)','4')
add('family_advantage_ratio',r'The $9.9\times$ family advantage and $p=0.021$','9.9')
add('sign_flip_p',r'The $9.9\times$ family advantage and $p=0.021$','0.021')
# histogram rows in paragraph
add('family_hist_pass',r"The family's histogram row is 14/20",'14')
add('family_hist_mean',r"(mean $\log^2$ $0.0119$), so its pass count",'0.0119')
add('family_hist_pass',r'(11/20 against 14/20) is $-0.15$','14')
add('paired_hist_pass_ci_low',r'is $-0.15$ with interval $[-0.45,+0.15]$','-0.45')
add('paired_hist_pass_ci_high',r'is $-0.15$ with interval $[-0.45,+0.15]$','+0.15')
add('hist_continuous_advantage',r'continuous loss favours the family by $+0.1056$','+0.1056')
add('hist_continuous_ci_low',r'$[+0.0091,+0.277]$','+0.0091')
add('hist_continuous_ci_high',r'$[+0.0091,+0.277]$','+0.277')

spec['occurrences']=occ
MAP.with_suffix('.yaml.bak_g1c').write_text(MAP.read_text(encoding='utf-8'),encoding='utf-8')
MAP.write_text(yaml.safe_dump(spec,sort_keys=False,allow_unicode=False,width=4000),encoding='utf-8')
print('written',len(occ),'occurrences')
