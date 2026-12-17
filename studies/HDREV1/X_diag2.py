import os, sys
os.environ["CUDA_VISIBLE_DEVICES"]="-1"
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\studies\HDREV1")
import numpy as np, awkward as ak, uproot
from X_common import mass_form2
p = r"D:/cms_opendata/12365/Run2012B_DoubleMuParked.root"
t = uproot.open(p)["Events"]
arr = t.arrays(["nMuon","Muon_pt","Muon_eta","Muon_phi","Muon_dxy","Muon_dxyErr","Muon_charge"],
               entry_start=0, entry_stop=1000000, library="ak")
n = np.asarray(arr["nMuon"], dtype=np.int64); s = n==2; sub = arr[s]
# independent flatten/reshape path
def col(name, i):
    return ak.to_numpy(ak.flatten(sub[name], axis=1)).astype(np.float64).reshape(-1,2)[:, i]
pt1=col("Muon_pt",0); pt2=col("Muon_pt",1)
e1=col("Muon_eta",0); e2=col("Muon_eta",1)
f1=col("Muon_phi",0); f2=col("Muon_phi",1)
d1=col("Muon_dxy",0); d2=col("Muon_dxy",1)
r1=col("Muon_dxyErr",0); r2=col("Muon_dxyErr",1)
q1=col("Muon_charge",0); q2=col("Muon_charge",1)
acc=(pt1>3.5)&(pt2>3.5)&(abs(e1)<2.4)&(abs(e2)<2.4)
m=mass_form2(pt1,e1,f1,pt2,e2,f2)
for lab,mask in (("os",(q1*q2<0)),("ss",(q1*q2>0))):
    mm = acc & mask & (m>=2.6) & (m<4.1)
    print(lab, "rows", int(mm.sum()),
          "d1==-999", float(np.mean(d1[mm]==-999)), "d2==-999", float(np.mean(d2[mm]==-999)),
          "either", float(np.mean((d1[mm]==-999)|(d2[mm]==-999))))
# also both-999
mm = acc & (q1*q2>0) & (m>=2.6) & (m<4.1)
print("ss both -999 frac", float(np.mean((d1[mm]==-999)&(d2[mm]==-999))), "i1 only", float(np.mean((d1[mm]==-999)&(d2[mm]!=-999))), "i2 only", float(np.mean((d1[mm]!=-999)&(d2[mm]==-999))))
