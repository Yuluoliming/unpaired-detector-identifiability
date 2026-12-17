import os, json
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
from hd import *

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\HDREV2"
cnt = json.load(open(os.path.join(OUT, "A_counts.json")))
TAB = {"z": ("both", 60., 120., 1), "charm_os": ("os", 2.6, 4.1, 2), "charm_ss": ("ss", 2.6, 4.1, 2),
       "ups_os": ("os", 8.5, 11.5, 2), "ups_ss": ("ss", 8.9, 10.9, 2)}
res = {}
for tag in "BC":
    c = cnt[tag]
    for stem, (sign, lo, hi, form) in TAB.items():
        z = np.load(os.path.join(OUT, "A_%s_%s.npz" % (stem, tag)))
        m = z["m"]; n = m.size
        e = z["entry"]
        r = {}
        r["1_entry_incr"] = bool(np.all(np.diff(e) > 0)) and e.min() >= 0 and e.max() < c["events"]
        f = lambda k: z[k].astype(np.float64)
        pt1, eta1, phi1, pt2, eta2, phi2 = [f(k) for k in ["pt1", "eta1", "phi1", "pt2", "eta2", "phi2"]]
        ma = (mass_form1 if form == 1 else mass_form2)(pt1, eta1, phi1, pt2, eta2, phi2)
        mb = (mass_form2 if form == 1 else mass_form1)(pt1, eta1, phi1, pt2, eta2, phi2)
        r["2_maxrel_same_form"] = float(np.max(np.abs(ma - m) / m))
        r["2_maxrel_other_form"] = float(np.max(np.abs(mb - m) / m))
        okacc = bool(np.all((pt1 > 3.5) & (pt2 > 3.5) & (np.abs(eta1) < 2.4) & (np.abs(eta2) < 2.4)))
        okm = bool(np.all((m >= lo) & (m < hi)))
        r["3_acc_and_range"] = okacc and okm and bool(np.all(np.abs(z["q1"]) == 1))
        for s, nm in [("dxy1", "dxyErr1"), ("dxy2", "dxyErr2")]:
            r["5_viol_" + s] = int(np.sum((z[s] == -999) != (z[nm] == -999)))
        r["6_nan"] = int(sum(np.isnan(z[k]).sum() for k in ["m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2"]))
        r["rows"] = n
        r["rows_match_counts"] = (n == c["rows"][stem])
        if stem == "z":
            r["os_ss"] = (int(z["os"].sum()) == c["rows"]["z_os"], int((~z["os"]).sum()) == c["rows"]["z_ss"])
        res[tag + "_" + stem] = r
        if stem == "charm_os":
            e_co = set(e.tolist())
        if stem == "ups_os":
            e_uo = set(e.tolist())
    res[tag + "_4_overlap_charm_ups_os"] = len(e_co & e_uo)
    res[tag + "_7"] = (c["in_acceptance"] >= c["rows"]["z"], c["rows"]["z_os"] + c["rows"]["z_ss"] == c["rows"]["z"])
for k, v in res.items():
    print(k, v)
