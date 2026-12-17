import numpy as np, os
d = np.load("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz")
def mass(pt1, eta1, phi1, pt2, eta2, phi2):
    M = 0.1056583755
    px1 = pt1*np.cos(phi1); py1 = pt1*np.sin(phi1); pz1 = pt1*np.sinh(eta1)
    px2 = pt2*np.cos(phi2); py2 = pt2*np.sin(phi2); pz2 = pt2*np.sinh(eta2)
    e1 = np.sqrt(px1*px1+py1*py1+pz1*pz1+M*M); e2 = np.sqrt(px2*px2+py2*py2+pz2*pz2+M*M)
    P4 = [e1+e2, px1+px2, py1+py2, pz1+pz2]
    m2 = P4[0]**2-P4[1]**2-P4[2]**2-P4[3]**2
    return np.sqrt(np.maximum(m2, 0.0))
mr = mass(d["reco_pt1"], d["reco_eta1"], d["reco_phi1"], d["reco_pt2"], d["reco_eta2"], d["reco_phi2"])
mg = mass(d["gen_pt1"], d["gen_eta1"], d["gen_phi1"], d["gen_pt2"], d["gen_eta2"], d["gen_phi2"])
sel = (mr >= 81.0) & (mr < 101.0)
print("n", mr.size, "selected", int(sel.sum()))
print("gen mass selected: min %.3f max %.3f median %.3f" % (mg[sel].min(), mg[sel].max(), np.median(mg[sel])))
diffs = mg[sel] - mr[sel]
print("diff mg-mr: median %.4f  q01 %.3f q99 %.3f  max|.| %.3f" % (np.median(diffs), np.quantile(diffs,0.01), np.quantile(diffs,0.99), np.max(np.abs(diffs))))
for thr in (1.0, 2.0, 5.0, 10.0, 20.0):
    print("frac |mg-mr|>%.0f: %.5f  n=%d" % (thr, np.mean(np.abs(diffs)>thr), int(np.count_nonzero(np.abs(diffs)>thr))))
print("worst rows:")
ii = np.argsort(-np.abs(diffs))[:8]
for i in ii:
    print("  idx", int(i), "mr %.3f mg %.3f" % (mr[i], mg[i]), "reco pt", float(d["reco_pt1"][i]), float(d["reco_pt2"][i]), "gen pt", float(d["gen_pt1"][i]), float(d["gen_pt2"][i]))
