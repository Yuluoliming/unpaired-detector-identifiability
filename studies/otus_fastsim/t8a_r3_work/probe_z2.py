import json,sys
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y4_ladder_z.json',encoding='utf-8'))
print("status",d.get('status'),"wall",d.get('wall_s'),"updated?")
st=d['steps']; order=d.get('step_order',[])
print("n steps in file",len(st),"order",len(order))
for k in order:
    if k in st:
        s=st[k]
        f=s.get('fit_0p02')
        if f: print("  %-16s mu=%.6f sigma=%.6f chi2=%.2f"%(k,f['mu'],f['sigma'],f['chi2_ndf']))
        else: print("  %-16s FAILED %s"%(k,str(s.get('error'))[:80]))
    else:
        print("  %-16s MISSING"%k)
print("bootstrap:",json.dumps({k:(v if not isinstance(v,dict) else {kk:v[kk] for kk in v if kk in ('n_boot','n_ok')}) for k,v in (d.get('bootstrap') or {}).items()},ensure_ascii=False)[:400])
