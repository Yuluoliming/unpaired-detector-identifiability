import numpy as np, json
from scipy import stats

d = np.load(r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz")

def arrs(prefix):
    return {c: d[prefix + "__" + c] for c in ("m","pt","y","pt1","eta1","pt2","eta2")}

def derived(a):
    pt1,eta1,phi = a["pt1"],a["eta1"],None
    return a

def pair_pt(a):
    # pair pT needs phi; recompute from pt,y,m? use pt only approx not valid -> check keys
    return None

for st, f in (("jpsi","D:/otus_program_data/otus_fastsim/priors/fsr_v1/jpsi_fsr_v1.npz"), ("psi2s","D:/otus_program_data/otus_fastsim/priors/fsr_v1/psi2s_fsr_v1.npz")):
    fz = np.load(f)
    old = arrs(st)
    out = {}
    for v in ("m","pt","eta1","pt1","pt2","eta2"):
        out[v] = float(stats.ks_2samp(fz[v], old[v]).statistic)
    print(st, {k: round(v,5) for k,v in out.items()}, "n_new", fz["m"].size, "n_old", old["m"].size)
