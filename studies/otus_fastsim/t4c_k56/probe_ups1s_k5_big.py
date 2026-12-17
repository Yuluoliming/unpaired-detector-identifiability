
import sys, os, json
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import numpy as np
import t4c_k6_common as K
import t4c_k6_run as R

K.set_bias_suffix("_smoke")
def coords(label):
    return int(label[1]), int(label[3])

for state in ("ups1s", "psi2s", "jpsi"):
    spec = K.C.REGIONS[state]
    for side in ("noFSR", "FSR"):
        sd = R.prepare_side(state, "biased", side)
        idx = R.cell_index_map(sd)
        for label in ("e0p1","e0p2","e0p3","e1p1","e1p2","e2p1","e2p2"):
            ie, ip = coords(label)
            ii = idx[ie*5+ip]
            m = sd["m_reco"][ii]; w = sd["w"][ii]
            if len(m)==0: continue
            mm = K.weighted_median_sigma68(m, w)
            h, sw2 = K.hist_w(m, w, spec)
            ws = K.window_stats(h, sw2, spec)
            nz = h[h>0]
            imax = int(np.argmax(h))
            centers = K.C.bin_centers(spec)
            print(state, side, label, "n=%d sumw=%.1f neff=%.1f"%(len(m), ws["sum_w"], ws["n_eff"]),
                  "m_ref=%.5f sig68=%.5f"%(mm["median"], mm["sigma68"]),
                  "peak_bin=%.4f peak_w=%.2f nz=%d maxw=%.2f minw=%.4f"%(centers[imax], h[imax], len(nz), w.max(), w.min()))
