# -*- coding: utf-8 -*-
import importlib.util, sys
from pathlib import Path
import numpy as np
P = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
spec = importlib.util.spec_from_file_location("l8mod", Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")/"t8a_r3_l8_fsroff_world.py")
l8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(l8)
def load_chain(path, prefix_candidates=("",)):
    d = np.load(path)
    print(path.name, "keys", list(d.files))
    pref = None
    for p in prefix_candidates:
        if (p + "global_bin") in d.files:
            pref = p; break
    if pref is None:
        raise KeyError(path.name + " no global_bin among " + str(list(d.files)))
    gb = d[pref+"global_bin"].astype(np.int64); w = d[pref+"weight"].astype(np.float64)
    ei = d[pref+"event_index"].astype(np.int64) if (pref+"event_index") in d.files else None
    return {"global_bin": gb, "weight": w, "event_index": ei, "pref": pref}
our_o = load_chain(P/"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_l7l8/l8_chain_o_ups1s_A.npz")
our_e = load_chain(P/"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_l7l8/l8_chain_e_ups1s_A.npz")
st_e = load_chain(P/"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_ups1s_nominal_nominal_nominal.npz")
st_o = load_chain(P/"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_conia_ups1s.npz", ("", "ups__"))
keep = [2,3,7,8,12,13,17,18]
alpha, nn = 1.3818328211835402, 29.853843142828072
hist = {}
for name, ch in (("our_o",our_o),("stored_o",st_o),("our_e",our_e),("stored_e",st_e)):
    c,v,_ = l8.chain_hist(ch["global_bin"], ch["weight"], "ups1s", keep)
    c,v = l8._ups_slice("ups1s", c, v)
    hist[name] = (c,v)
    print(name, "n", ch["global_bin"].size, "sumw", float(ch["weight"].sum()), "hist sum", float(c[keep].sum()))
oc,ov = hist["our_o"]
for name_e in ("our_e","stored_e"):
    ec,ev = hist[name_e]
    fo = l8.fit_multi(oc[keep].sum(0),ov[keep].sum(0),"ups1s",alpha,nn,(0.05,0.10,0.20,0.30))
    fe = l8.fit_multi(ec[keep].sum(0),ev[keep].sum(0),"ups1s",alpha,nn,(0.05,0.10,0.20,0.30))
    print("pair", name_e, "O sigma", fo["sigma"], "mu", fo["mu"], "E sigma", fe["sigma"], "mu", fe["mu"], "rel_sigma_pct", 100*(fe["sigma"]-fo["sigma"])/fo["sigma"], "rel_mu_pct", 100*(fe["mu"]-fo["mu"])/fo["mu"], "objE", fe["objective"])
