import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
de=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_e_jpsi_v7_nominal_nominal.npz")
me=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_chain_e_jpsi_A.npz")
ga=de["global_bin"].astype(np.int64); wa=de["weight"].astype(np.float64); ea=de["event_index"].astype(np.int64)
gb=me["global_bin"].astype(np.int64); wb=me["weight"].astype(np.float64); eb=me["event_index"].astype(np.int64)
print("sizes",ga.size,gb.size,"sumw",wa.sum(),wb.sum())
n=min(ga.size,gb.size)
mis=np.nonzero(ga[:n]!=gb[:n])[0]
print("first mismatch idx",mis[:5] if mis.size else None,"n mismatch",mis.size)
if mis.size:
    i=int(mis[0]); print("around",i,"stored gb",ga[i-3:i+5],"mine",gb[i-3:i+5])
    print("stored ev",ea[i-3:i+5],"mine ev",eb[i-3:i+5])
    print("stored w",wa[i-3:i+5],"mine w",wb[i-3:i+5])
# compare per-event totals for a few events
for ev in [0,1,2,100,1000]:
    sa=wa[ea==ev].sum(); sb=wb[eb==ev].sum(); na=(ea==ev).sum(); nb=(eb==ev).sum()
    print("ev",ev,"n",na,nb,"sumw",sa,sb)
# overall histogram diff by bin (1900 bins)
ba=np.bincount(ga%1900,weights=wa,minlength=1900); bb=np.bincount(gb%1900,weights=wb,minlength=1900)
print("hist maxdiff",np.abs(ba-bb).max(),"sum",ba.sum(),bb.sum())
