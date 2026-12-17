import numpy as np, os
def chain_hist(path, region="z"):
    d = np.load(path)
    if region + "__global_bin" in d.files:
        gb, w = d[region+"__global_bin"], d[region+"__weight"]
    else:
        gb, w = d["global_bin"], d["weight"]
    gb = np.asarray(gb, np.int64); w = np.asarray(w, np.float64)
    return np.bincount(gb, weights=w, minlength=40000).reshape(20,2000), np.bincount(gb, weights=w*w, minlength=40000).reshape(20,2000)
cells = [3,4,8,9,13,14,18,19]
h_o,_ = chain_hist("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz")
h_e,_ = chain_hist("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_nominal_nominal_nominal.npz")
h_p,_ = chain_hist("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_genmass_e.npz")
ho = h_o[cells].sum(0); he = h_e[cells].sum(0); hp = h_p[cells].sum(0)
edges = np.arange(2000)*0.02 + 70.0
for name, h in (("O",ho),("E",he),("Ep",hp)):
    c = np.cumsum(h); tot = c[-1]
    q = lambda f: edges[np.searchsorted(c, f*tot)]
    print(name, "n=%.0f  q01=%.2f q05=%.2f q16=%.2f q50=%.2f q84=%.2f q95=%.2f q99=%.2f" % (
        tot, q(0.01), q(0.05), q(0.16), q(0.50), q(0.84), q(0.95), q(0.99)))
    print("   frac in [81,101) = %.4f  sigma68=%.3f" % (h[(edges>=81)&(edges<101)].sum()/tot, 0.5*(q(0.84)-q(0.16))))
# truth mass distributions (no B0): E' = gen mass at selected idx; O = gen mass all
d = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz")
def mass(pt1,eta1,phi1,pt2,eta2,phi2):
    M = 0.1056583755
    px1=pt1*np.cos(phi1); py1=pt1*np.sin(phi1); pz1=pt1*np.sinh(eta1)
    px2=pt2*np.cos(phi2); py2=pt2*np.sin(phi2); pz2=pt2*np.sinh(eta2)
    e1=np.sqrt(px1**2+py1**2+pz1**2+M*M); e2=np.sqrt(px2**2+py2**2+pz2**2+M*M)
    return np.sqrt(np.maximum((e1+e2)**2-(px1+px2)**2-(py1+py2)**2-(pz1+pz2)**2,0))
mg = mass(d["gen_pt1"],d["gen_eta1"],d["gen_phi1"],d["gen_pt2"],d["gen_eta2"],d["gen_phi2"])
mr = mass(d["reco_pt1"],d["reco_eta1"],d["reco_phi1"],d["reco_pt2"],d["reco_eta2"],d["reco_phi2"])
sel = (mr>=81)&(mr<101)
for name, arr in (("gen_all", mg), ("gen_selected", mg[sel]), ("reco_selected", mr[sel])):
    a = np.sort(arr)
    q = lambda f: a[int(f*(a.size-1))]
    print(name, "n=%d  q01=%.2f q16=%.2f q50=%.2f q84=%.2f q99=%.2f sigma68=%.3f" % (
        a.size, q(0.01), q(0.16), q(0.50), q(0.84), q(0.99), 0.5*(q(0.84)-q(0.16))))
print("frac gen_selected in [70,110) = %.4f ; gen_all = %.4f" % (
    np.mean((mg[sel]>=70)&(mg[sel]<110)), np.mean((mg>=70)&(mg<110))))
