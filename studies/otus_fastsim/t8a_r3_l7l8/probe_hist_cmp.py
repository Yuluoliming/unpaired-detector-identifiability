import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]; sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t8a_u6_compare as cmp
import t8a_r3_l8_fsroff_world as L8
import otus_fastsim.anchors.cells as C
o=cmp.load_chain(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz","jpsi")
cnt1,sw1=cmp.hist_one(o,"jpsi",cmp.cells_of("jpsi"),None)
keep=[C.cell_index(i,j) for (i,j) in C.cells_for("onia")]
cnt2,sw2,_=L8.chain_hist(o["gb"],o["w"],"jpsi",keep)
print("shapes",cnt1.shape,cnt2.shape,"n_entries",o["gb"].size,"sumw",o["w"].sum())
print("max diff counts",np.abs(cnt1-cnt2).max(),"sumw diff",np.abs(sw1-sw2).max())
print("sums",cnt1.sum(),cnt2.sum(), cnt1[keep].sum(), sw1[keep].sum())
alpha,n = 1.4812369302394877, 29.853843142828072
f1=cmp.fit_one(cnt1,sw1,"jpsi",alpha=alpha,n=n)
print("cmp fit params", list(f1.params))
res=L8.fit_one(cnt2[keep].sum(0),sw2[keep].sum(0),"jpsi",alpha,n,0.02)
print("my fit merged keep",res["params"],res["objective"])
resall=L8.fit_one(cnt1.sum(0),sw1.sum(0),"jpsi",alpha,n,0.02)
print("my fit merged cmp hist all cells",resall["params"],resall["objective"])
