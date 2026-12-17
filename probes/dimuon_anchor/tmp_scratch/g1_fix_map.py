import sys, yaml
from pathlib import Path
ROOT=Path('.').resolve(); sys.path.insert(0,str(ROOT/'code'/'tools'))
import check_paper_numbers as cpn
MAP=ROOT/'C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
spec=yaml.safe_load(MAP.read_text(encoding='utf-8'))
G='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/g1_paper_values.json'
qs=spec['quantities']
qs['res_family_train_pct']['source']={'kind':'json','file':G,'path':['family_train_residual_pct']}
qs['res_family_train_pct']['description']='median absolute width residual of the five-parameter family on the 12 training cells, matched protocol, percent'
qs['hist_pass_diff']={'category':'result','description':'paired histogram pass-fraction difference, network minus family','source':{'kind':'json','file':G,'path':['paired_hist','delta_pass_network_minus_family']}}
C=cpn.Checker(MAP).collapsed
def make_anchor(p,t):
    for w in (40,60,80,110,150,200):
        a0,b0=max(0,p-w),min(len(C),p+len(t)+w); anc=C[a0:b0].strip(); lead=len(C[a0:b0])-len(C[a0:b0].lstrip()); rel=p-a0-lead
        if C.count(anc)!=1: continue
        nth,start=0,0
        while True:
            q=anc.find(t,start)
            if q<0 or q>rel: break
            nth+=1; start=q+1
        if anc.find(t,0)<0: continue
        q,start=-1,0
        for _ in range(nth): q=anc.find(t,start); start=q+1
        if q==rel: return anc,nth
    raise RuntimeError(t)
ctx=cpn.collapse(r'(11/20 against 14/20) is $-0.15$')
assert C.count(ctx)==1
p=C.find(ctx); pos=C.find('-0.15',p,p+len(ctx)); anc,n=make_anchor(pos,'-0.15')
spec['occurrences'].append({'quantity':'hist_pass_diff','anchor':anc,'text':'-0.15','nth':n,'round':'auto','section':'round6'})
MAP.write_text(yaml.safe_dump(spec,sort_keys=False,allow_unicode=False,width=4000),encoding='utf-8')
print('added',anc)
