import sys, time; sys.dont_write_bytecode=True
from common import *
t0=time.time()
m=np.load(KIT+r"\j\model_rows.npz")
print(m.files, {k:(m[k].dtype,m[k].shape) for k in m.files}, time.time()-t0, flush=True)
mass=m["mass"].astype(np.float64); N=len(mass)
win=(mass>=2.95)&(mass<3.25)
nwin=int(win.sum()); print("rows",N,"window",nwin,flush=True)
pre=m["pt_pre"].astype(np.float64)[win]; ay=m["absy_pre"].astype(np.float64)[win]
lo=m["mu_lo"].astype(np.float64)[win]; hi=m["mu_hi"].astype(np.float64)[win]; pt=m["pt"].astype(np.float64)[win]
above_all=(m["mu_lo"].astype(np.float64)>=8)&(m["mu_hi"].astype(np.float64)>=13)
print("rows above steps (all)",int(above_all.sum()),"in window & above", int((above_all&win).sum()), flush=True)
b=(pre/30)**4; x=np.log(pre/30)
ilo=binof(lo,E_LO); ihi=binof(hi,E_HI); ipt=binof(pt,PT,clip=False); ipre=binof(pre,PRE); iy=binof(ay,Y)
print("window rows with no PT bin:",int((ipt<0).sum()),"; pre outside PRE edges:",int(((pre<PRE[0])|(pre>=PRE[-1])).sum()),flush=True)
key=(((ipre.astype(np.int64)*7+iy)*21+ilo)*20+ihi)*21+(ipt+1)
uk,inv=np.unique(key,return_inverse=True)
Bg=np.bincount(inv,weights=b); xg=np.bincount(inv,weights=b*x)/Bg
k=uk; ipt_g=(k%21)-1; k//=21; ihi_g=k%20; k//=20; ilo_g=k%21; k//=21; iy_g=k%7; ipre_g=k//7
ngroups=len(uk)
keep=(E_LO[ilo_g]>=8.5)&(E_HI[ihi_g]>=13.5)
print("groups",ngroups,"kept",int(keep.sum()),flush=True)
# data hist
d=np.load(KIT+r"\j5\data_rows.npz"); s1=np.load(OUT+r"\s1_data.npz"); v=s1["v"]
sel=(d["mu_lo"]>=8.5)&(d["mu_hi"]>=13.5)
dl=binof(d["mu_lo"][sel],E_LO); dh=binof(d["mu_hi"][sel],E_HI); vs=v[sel]
d_lo=np.bincount(dl,weights=vs,minlength=21); d_hi=np.bincount(dh,weights=vs,minlength=20)
dy=binof(d["absy"][sel],Y); dp=binof(d["pt"][sel],PT,clip=False); ok=dp>=0
fl=dy[ok]*20+dp[ok]
d_pt=np.bincount(fl,weights=vs[ok],minlength=140).reshape(7,20); v_pt=np.bincount(fl,weights=vs[ok]**2,minlength=140).reshape(7,20)
print("data pairs used",int(sel.sum()),"with PT bin",int(ok.sum()),"d_lo",d_lo.round(1),"d_hi",d_hi.round(1))
print("valid per y bin",(d_pt>300).sum(1),"free e1",int(((E_LO[1:]<=14)&(d_lo>0)).sum()),"free e2",int(((E_HI[1:]<=20)&(d_hi>0)).sum()))
np.savez(OUT+r"\s2_groups.npz", ilo=ilo_g[keep],ihi=ihi_g[keep],ipt=ipt_g[keep],iy=iy_g[keep],B=Bg[keep],xg=xg[keep],d_lo=d_lo,d_hi=d_hi,d_pt=d_pt,v_pt=v_pt,nrows=N,nwin=nwin,ngroups=ngroups,nabove=int(above_all.sum()),nabovewin=int((above_all&win).sum()))
print("time",time.time()-t0)
