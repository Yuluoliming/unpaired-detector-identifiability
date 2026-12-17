import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]; sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t8a_u6_compare as cmp, t8a_r3_l8_fsroff_world as L8
import otus_fastsim.anchors.cells as C
keep=[C.cell_index(i,j) for (i,j) in C.cells_for("onia")]
d=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz")
gb_s=d["jpsi__global_bin"].astype(np.int64); w_s=d["jpsi__weight"].astype(np.float64)
m=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_chain_o_jpsi_A.npz")
gb_m=m["global_bin"].astype(np.int64); w_m=m["weight"].astype(np.float64)
print("gb equal",np.array_equal(gb_s,gb_m))
dw=w_m-w_s
print("dw max",np.abs(dw).max(),"nonzero",np.count_nonzero(dw),"dw sum",dw.sum())
cs,sw_s=cmp.hist_one({"gb":gb_s,"w":w_s,"ei":None,"sumw2":None},"jpsi",keep,None)
cm,sw_m,_=L8.chain_hist(gb_m,w_m,"jpsi",keep)
print("maxdiff cs-cm kept",np.abs(cs[keep]-cm[keep]).max())
print("fit cs",L8.fit_one(cs[keep].sum(0),sw_s[keep].sum(0),"jpsi",1.4812369302394877,29.853843142828072,0.02)["params"])
print("fit cm",L8.fit_one(cm[keep].sum(0),sw_m[keep].sum(0),"jpsi",1.4812369302394877,29.853843142828072,0.02)["params"])
# also compare per-cell counts between stored and saved chain directly
print("per-cell count diff",[float(np.abs(cs[c]-cm[c]).max()) for c in keep])
