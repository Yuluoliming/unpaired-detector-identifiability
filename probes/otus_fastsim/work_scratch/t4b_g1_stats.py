import csv, json, statistics, sys
def load(p):
    rows=[]
    with open(p, newline='') as f:
        rd=csv.DictReader(f)
        for r in rd: rows.append(r)
    return rows
out={}
for tag,p in [("qed_off","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4b_g1/jpsi_qedoff.csv"),("qed_on","C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4b_g1/jpsi_qedon.csv")]:
    rows=load(p); m=[float(r["m"]) for r in rows]
    n=len(m)
    d={"n":n}
    for cut in (3.0,2.9):
        k=sum(1 for x in m if x<cut)
        d[f"m_lt_{cut}"]=k; d[f"frac_m_lt_{cut}"]=k/n
    d["m_min"]=min(m); d["m_max"]=max(m); d["m_median"]=statistics.median(m)
    d["m_p01"]=sorted(m)[max(0,int(0.01*n)-1)]; d["m_p99"]=sorted(m)[min(n-1,int(0.99*n))]
    ng=[int(r["n_fsr_gamma"]) for r in rows]
    d["mean_n_fsr_gamma"]=sum(ng)/n
    d["frac_any_gamma"]=sum(1 for x in ng if x>0)/n
    hist={}
    for x in ng: hist[str(x)]=hist.get(str(x),0)+1
    d["n_fsr_gamma_hist"]=dict(sorted(hist.items(), key=lambda kv:int(kv[0])))
    eg=[float(r["e_fsr_gamma_sum"]) for r in rows]
    d["mean_e_fsr_gamma_sum"]=sum(eg)/n
    mon=[float(r["m_onium"]) for r in rows]
    d["m_onium_min"]=min(mon); d["m_onium_max"]=max(mon)
    out[tag]=d
print(json.dumps(out, indent=2))
