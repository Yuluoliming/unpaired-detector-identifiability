
import json,yaml,re,os,csv,collections
mp=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8')); qs=mp['quantities']
cr=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/check_result.json',encoding='utf-8'))
occ=collections.defaultdict(list)
for o in mp['occurrences']: occ[o['quantity']].append(o)
val={}; lines=collections.defaultdict(list)
for r in cr['results']:
    lines[r['quantity']].append(r['line'])
    if r.get('computed') is not None and r['quantity'] not in val: val[r['quantity']]=r['computed']
rows=[]
for i,l in enumerate(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md',encoding='utf-8').read().splitlines(),1):
    s=l.strip()
    if s.startswith('>'): s=s[1:].strip()
    if not s.startswith('|'): continue
    cells=[c.strip() for c in s.strip('|').split('|')]
    if len(cells)<2 or cells[0].lower()=='quantity' or set(cells[0])<=set('-: '): continue
    rows.append((i,s,cells))
def nums(t):
    out=[]; t=t.replace('{,}','')
    for m in re.finditer(r'(?<![A-Za-z0-9_])[-+]?\d[\d,]*(?:\.\d+)?(?:\\times10\^\{?[-+]?\d+\}?|e[-+]?\d+)?',t):
        s=m.group(0)
        try:
            if '\\times10^' in s:
                a,b=re.split(r'\\times10\^',s); v=float(a.replace(',',''))*10**int(b.strip('{}'))
            elif re.search(r'\de[-+]?\d',s,re.I): v=float(s.replace(',',''))
            else: v=float(s.replace(',',''))
        except: continue
        out.append((s,v))
    return out
resq=[q for q in qs if qs[q].get('category')=='result']
manual={
 'a0_marginal':('44','0.169 vs computed 0.168945; same quantity under a different cited artifact'),
 'n_params_network':('59','20,574 exact; row cites checkpoint state_dict, qid cites q8_primary_endpoint.json'),
 'z_ref_sigma':('61','1477 exact; row 61 gives 1477 +/- 2 MeV'),
 'gauge_ks_gap':('69','0.042 vs 0.041582'),
 'gauge_w1_gap':('69','0.060 vs 0.059804'),
 'gauge_w_gap':('69','0.018 vs 0.018143'),
 'sigma_phi_over_a0':('16','2324 vs 2323.459; paper says about 2300'),
 'scaling_best4':('46','1.13 vs 1.130609'),
 'psi2s_ratio':('66','0.966 vs 0.966363'),
 'ups_ratio':('66','0.975 vs 0.975118'),
 'mass_independence_cells':('66','denominator 10 in 9/10 and 5/10'),
}
out=[]; cnt=collections.Counter()
for qid in sorted(resq):
    q=qs[qid]; src=(q.get('source') or {}); f=src.get('file','').replace('\\','/')
    has=bool(occ.get(qid)); v=val.get(qid)
    cvrows=[]; present=False
    if f:
        base=os.path.basename(f)
        for i,s,cells in rows:
            if base in s:
                cvrows.append(i)
                if v is not None:
                    for tok,x in nums(s):
                        for y in (x,x/100,x*100,x/1000,x*1000):
                            if abs(y-float(v))<=max(1e-9,abs(float(v))*0.01): present=True
    if not has:
        verdict='NO_OCCURRENCE'; note='registered but no paper occurrence'
    elif v is None:
        verdict='UNSOURCED_NO_COMPUTED'; note='occurrence exists but no computable artifact'
    elif not f:
        verdict='NO_ROW'; note='no artifact file to key CURRENT_VALUES row'
    elif not cvrows:
        verdict='NO_ROW'; note='CURRENT_VALUES has no row citing '+os.path.basename(f)
    elif present:
        verdict='MATCH'; note='row cites same artifact and contains a numeric match within 1%; semantic identity not proven'
    else:
        verdict='NO_CORRESPONDING_ROW'; note='row(s) cite same artifact for a different quantity'
    if qid=='cm_bins_high':
        verdict='MISMATCH'; note='artifact n_bins=35; CV line 67 says 0/36'
    cnt[verdict]+=1
    ms=manual.get(qid)
    out.append({'quantity':qid,'description':q.get('description',''),'category':q.get('category'),'has_occurrence':has,'computed':('' if v is None else v),'source_file':f,'cv_rows':';'.join(map(str,cvrows)),'cv_value_present':present,'paper_lines':';'.join(map(str,sorted(set(lines.get(qid,[]))))),'verdict':verdict,'note':note,'manual_spot_check':('' if not ms else 'CV line '+ms[0]+': '+ms[1])})
with open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/cv_crosscheck.csv','w',newline='',encoding='utf-8') as fh:
    w=csv.DictWriter(fh,fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print('result qids',len(resq),'rows',len(out),dict(cnt))
print('with computed+occ',len([x for x in out if x['computed']!='' and x['has_occurrence']]))
print('no computed',len([x for x in out if x['computed']=='']))
print('manual',len([x for x in out if x['manual_spot_check']]))
by=collections.defaultdict(list)
for qid,q in qs.items():
    if q.get('category') not in ('result','derived'): continue
    if qid not in val: continue
    try: by[round(float(val[qid]),12)].append(qid)
    except: pass
groups=[(v,ids) for v,ids in by.items() if len(ids)>1]
groups.sort(key=lambda t:(-len(t[1]),t[0]))
known={
 frozenset(['train12_slope','train_hist_slope']):'DUPLICATE_SAME_JSON_PATH',
 frozenset(['closure_median_pct','unc_median_pct']):'DUPLICATE_SAME_EXPR',
 frozenset(['closure_seed_pct','unc_median_seed_pct']):'DUPLICATE_SAME_EXPR',
 frozenset(['theta0_a0_pct','truth_constant_term_pct']):'DUPLICATE_SAME_EXPR',
 frozenset(['per_event_rebuilt_low_e6','per_event_rebuilt_percent_pct']):'DUPLICATE_SAME_UNDERLYING_UNIT_CONVERSION',
 frozenset(['z_voigt_min','z_table_voigt_0']):'DUPLICATE_SAME_UNDERLYING_TABLE_FORM',
 frozenset(['z_voigt_max','z_table_voigt_2']):'DUPLICATE_SAME_UNDERLYING_TABLE_FORM',
}
print('groups',len(groups),'qids',sum(len(i) for _,i in groups))
srows=[]
for v,ids in groups:
    info=[]
    for qid in sorted(ids):
        q=qs[qid]; src=q.get('source') or {}
        if q.get('expr'): s='expr: '+q['expr']
        elif src.get('file'): s=os.path.basename(src['file'])+' :: '+json.dumps(src.get('path',''),ensure_ascii=False)
        else: s=json.dumps(src,ensure_ascii=False)
        info.append(qid+' <- '+s)
    kind=known.get(frozenset(ids),'COINCIDENCE')
    srows.append({'value':v,'n':len(ids),'quantities':';'.join(sorted(ids)),'kind':kind,'definitions':' || '.join(info),'paper_lines':';'.join(sorted(set(str(l) for q in ids for l in lines.get(q,[]))))})
with open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/same_value_groups.csv','w',newline='',encoding='utf-8') as fh:
    w=csv.DictWriter(fh,fieldnames=list(srows[0].keys())); w.writeheader(); w.writerows(srows)
print(dict(collections.Counter(x['kind'] for x in srows)))
