import numpy as np
z = np.load(r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz")
d = {c: z["ups1s__"+c] for c in ("m","pt","y","pt1","eta1","q1","pt2","eta2","q2")}
print("n", d["m"].size)
print("m", float(d["m"].min()), float(d["m"].max()))
print("q1=+1 frac", float((d["q1"]>0).mean()), " q1xq2 all -1:", bool(np.all(d["q1"]*d["q2"]==-1)))
print("|y| max", float(np.abs(d["y"]).max()), " mu pt min", float(min(d["pt1"].min(), d["pt2"].min())), " |eta| max", float(max(np.abs(d["eta1"]).max(), np.abs(d["eta2"]).max())))
print("m<9.3 frac", float((d["m"]<9.3).mean()))
