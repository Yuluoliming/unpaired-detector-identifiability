import json, statistics
J=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json',encoding='utf-8'))
for v in ('both',):
    rm=[]; rs=[]
    for e in J['variants'][v]['entries']:
        if e.get('status')!='measured': continue
        r=e['err_bias_used']/e['err_bias']
        (rm if e['quantity']=='mu' else rs).append(r)
    print(v,'ratio boot/fit mu n=%d median=%.3f min=%.3f max=%.3f' % (len(rm),statistics.median(rm),min(rm),max(rm)))
    print(v,'ratio boot/fit sigma n=%d median=%.3f min=%.3f max=%.3f' % (len(rs),statistics.median(rs),min(rs),max(rs)))
print()
def ge3(state_filter, ipt_filter=None):
    out=[]
    for e in J['variants']['both']['entries']:
        if e.get('status')!='measured': continue
        if abs(e['pull'])<3: continue
        if state_filter and e['state'] not in state_filter: continue
        if ipt_filter is not None and int(e['ipt'])!=ipt_filter: continue
        out.append(e)
    return out
for st in ('jpsi','psi2s','ups1s'):
    a=ge3({st}); print('both ge3',st,len(a),[ (x['side'],x['cell'],x['model'],x['quantity'],round(x['pull'],3)) for x in a])
print()
print('both by_scope:')
for sc,d in J['variants']['both']['by_scope'].items(): print(' ',sc,d['n_measured'],d['n_abs_pull_ge_3'])
print('original by_scope:')
for sc,d in J['variants']['original']['by_scope'].items(): print(' ',sc,d['n_measured'],d['n_abs_pull_ge_3'])
print('filter_only by_scope:')
for sc,d in J['variants']['filter_only']['by_scope'].items(): print(' ',sc,d['n_measured'],d['n_abs_pull_ge_3'])
print()
nv=[]
for c in J['bootstrap']['cells']:
    s=c.get('summary') or {}
    for m,d in s.items():
        if d: nv.append((d.get('n_valid'), d.get('n_degenerate'), d.get('n_invalid'), c['state'],c['side'],c['cell'],m))
import collections
print('bootstrap summaries:',len(nv))
print('n_valid<200 count:',sum(1 for x in nv if x[0] is not None and x[0]<200))
print('n_valid min:',min(x[0] for x in nv if x[0] is not None))
print('cells with degenerate reps:', [(x[3],x[4],x[5],x[6],x[0],x[1]) for x in nv if x[1]])
print('cells with invalid reps:', [(x[3],x[4],x[5],x[6],x[0],x[2]) for x in nv if x[2]])