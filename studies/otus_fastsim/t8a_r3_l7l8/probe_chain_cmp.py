import sys, json, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]; sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t8a_u6_compare as cmp, t8a_r3_l8_fsroff_world as L8
import otus_fastsim.anchors.cells as C
keep=[C.cell_index(i,j) for (i,j) in C.cells_for("onia")]
d=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz")
gb_s=d["jpsi__global_bin"].astype(np.int64); w_s=d["jpsi__weight"].astype(np.float64)
m=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_chain_o_jpsi_A.npz")
gb_m=m["global_bin"].astype(np.int64); w_m=m["weight"].astype(np.float64)
print("stored",gb_s.size,gb_s.dtype,"mine",gb_m.size,gb_m.dtype)
print("same size",gb_s.size==gb_m.size)
if gb_s.size==gb_m.size:
    print("gb equal",np.array_equal(gb_s,gb_m),"maxdiff",np.abs(gb_s-gb_m).max())
    print("w allclose",np.allclose(w_s,w_m),"sum",w_s.sum(),w_m.sum())
cs,sw_s=cmp.hist_one({"gb":gb_s,"w":w_s,"ei":None,"sumw2":None},"jpsi",keep,None)
cm,sw_m,_=L8.chain_hist(gb_m,w_m,"jpsi",keep)
print("hist maxdiff",np.abs(cs-cm).max(),"sum",cs.sum(),cm.sum())
f=L8.fit_one(cm[keep].sum(0),sw_m[keep].sum(0),"jpsi",1.4812369302394877,29.853843142828072,0.02)
print("fit mine hist",f["params"],f["objective"])
f2=L8.fit_one(cs[keep].sum(0),sw_s[keep].sum(0),"jpsi",1.4812369302394877,29.853843142828072,0.02)
print("fit stored hist",f2["params"],f2["objective"])
