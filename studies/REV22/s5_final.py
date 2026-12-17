import sys, time; sys.dont_write_bytecode=True
from common import *
t0=time.time()
s1=np.load(OUT+r"\s1_data.npz"); s3=np.load(OUT+r"\s3_fit.npz"); s4=np.load(OUT+r"\s4_yc.npz")
w0=np.load(OUT+r"\s4_w0.npy"); b1=np.load(OUT+r"\s4_b1.npy").astype(np.int64); b2=np.load(OUT+r"\s4_b2.npy").astype(np.int64); win=np.load(OUT+r"\s4_win.npy")
d=np.load(KIT+r"\j5\data_rows.npz"); v=s1["v"]; ds=s1["dphi_s"]
ab=(d["mu_lo"]>=8)&(d["mu_hi"]>=13)
db1=(binof(d["mu_lo"][ab],E_LO)*20+binof(d["mu_hi"][ab],E_HI))*9+binof(d["absy"][ab],YT)
db2=binof(ds[ab],DP)*8+binof(d["abs_eta_hi"][ab],EH)
g1=np.maximum(np.bincount(db1,weights=v[ab],minlength=3780),0.0); g2=np.bincount(db2,weights=v[ab],minlength=104)
data_sum=v[ab].sum(); print("data_sum",data_sum,"g1 sum",g1.sum(),"g2 sum",g2.sum(),"T1 bins with g1>0",int((g1>0).sum()))
fit=(w0>0)&win; print("fit rows",int(fit.sum()))
T1,T2,rounds,move=rake(b1[fit],b2[fit],w0[fit],g1,g2)
print("rounds",rounds,"last move",move)
print("T1 zeros",int((T1==0).sum()),"of",T1.size,"; T2 zeros",int((T2==0).sum()),"of",T2.size,"; T2 ok bins",int((g2>=100).sum()))
w=w0*T1[b1]*T2[b2]
print("w sum",w.sum(),"finite",np.isfinite(w).all(),"w0 sum",w0.sum())
# check
m1=np.bincount(b1[fit],weights=(w0*T1[b1]*T2[b2])[fit],minlength=3780); m2=np.bincount(b2[fit],weights=(w0*T1[b1]*T2[b2])[fit],minlength=104)
print("check: max rel m1/g1-1 on g1>0:",np.abs(m1[g1>0]/g1[g1>0]-1).max()," on ok T2 bins m2/g2-1:",np.abs(m2[g2>=100]/g2[g2>=100]-1).max())
ans=dict(par=s3["par"],e1=s3["e1"],e2=s3["e2"],fit_passes=np.float64(s3["passes"]),yc=s4["yc"],T1=T1.reshape(21,20,9),T2=T2.reshape(13,8),
 rake_rounds=np.float64(rounds),w0_sum=np.float64(w0.sum()),w_first=w[:200000],w_sum=np.float64(w.sum()),a_low=s1["a_low"],a_high=s1["a_high"],
 dphi_s_first=ds[:200000],data_sum=np.float64(data_sum))
ans={k:np.asarray(x,dtype=np.float64) for k,x in ans.items()}
np.savez(OUT+r"\answers.npz",**ans)
print({k:x.shape for k,x in ans.items()}, len(ans))
print("time",time.time()-t0)
