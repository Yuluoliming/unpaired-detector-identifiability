import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
sys.path[0:0] = [r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\tmp_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\probes\otus_fastsim\work_scratch", r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim", r"C:\Users\AhrixMarin\Desktop\otus_program\src", r"C:\Users\AhrixMarin\Desktop\otus_program\tests"]; sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t8a_u6_compare as cmp, t8a_r3_l8_fsroff_world as L8
import otus_fastsim.anchors.cells as C
keep=[C.cell_index(i,j) for (i,j) in C.cells_for("onia")]
d=np.load(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz")
gb=d["jpsi__global_bin"].astype(np.int64); w=d["jpsi__weight"].astype(np.float64)
cs, sw_s = cmp.hist_one({"gb":gb,"w":w,"ei":None,"sumw2":None},"jpsi",keep,None)
cm, sw_m, m = L8.chain_hist(gb,w,"jpsi",keep)
print("nb check cmp",cmp.nbins("jpsi"),"L8",int(round((3.55-2.6)/0.0005)))
print("cmp sum",cs.sum(),"cm[keep] sum",cm[keep].sum())
print("maxdiff counts kept",np.abs(cs[keep]-cm[keep]).max())
print("maxdiff sumw2 kept",np.abs(sw_s[keep]-sw_m[keep]).max())
print("cmp per-cell sum",[round(float(cs[c].sum()),1) for c in keep])
print("cm  per-cell sum",[round(float(cm[c].sum()),1) for c in keep])
print("total entries",gb.size,"max cell",(gb//1900).max(),"min cell",(gb//1900).min())
