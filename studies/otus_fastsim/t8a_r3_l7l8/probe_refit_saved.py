import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]; sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t8a_r3_l8_fsroff_world as L8
import otus_fastsim.anchors.cells as C
keep=[C.cell_index(i,j) for (i,j) in C.cells_for("onia")]
m=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r3_l7l8\l8_chain_o_jpsi_A.npz")
gb=m["global_bin"].astype(np.int64); w=m["weight"].astype(np.float64)
c,s2,_=L8.chain_hist(gb,w,"jpsi",keep)
alpha,nn,src=L8.alpha_n("jpsi")
print("alpha,n",alpha,nn,src)
f=L8.fit_one(c[keep].sum(0),s2[keep].sum(0),"jpsi",alpha,nn,0.02)
print("v7style O from saved chain:",f["params"],f["objective"])
m2=L8.fit_multi(c[keep].sum(0),s2[keep].sum(0),"jpsi",alpha,nn,(0.02,0.03,0.04,0.05))
print("multi O:",m2["params"],m2["objective"])
