
# -*- coding: utf-8 -*-
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t4c_k6_common as K
import t4c_k6_run as R
import t4c_k5_run as K5

FAKE = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t4c_k56", "fake_ups1s")
os.makedirs(FAKE, exist_ok=True)
Z = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
z = np.load(Z)
st = "ups1s"
cols = ["m","pt","y","pt1","eta1","phi1","q1","pt2","eta2","phi2","q2"]
d = {c: np.asarray(z[st+"__"+c], dtype=np.float64) for c in cols}
keep = (d["pt1"]>2.5)&(np.abs(d["eta1"])<2.5)&(d["pt2"]>2.5)&(np.abs(d["eta2"])<2.5)
n = int(keep.sum())
d = {c: v[keep] for c,v in d.items()}
rng = np.random.default_rng(20261701)
w = np.exp(0.05*(d["pt"]-5.0)); w = np.clip(w, 0.2, 8.0); w = w/ w.mean()
print("n", n, "weight mean", w.mean(), "min", w.min(), "max", w.max())

def write(side, shift):
    dd = {c: d[c].copy() for c in cols}
    if shift:
        fac = 1.0 + shift
        for c in ("pt","pt1","pt2","m"): dd[c] = dd[c]*fac
        dd["y"] = d["y"]
    out = {c: dd[c] for c in cols}
    out["m_onium"] = dd["m"]
    out["n_fsr_gamma"] = np.zeros(n)
    out["e_fsr_gamma_sum"] = np.zeros(n)
    out["weight"] = w
    for c in list(out):
        out[st+"__"+c] = out[c]
    path = os.path.join(FAKE, "%s_%s_biased_v1.npz" % (st, side))
    np.savez(path, **out)
    man = {"task":"fake", "state":st, "qc":{"n_rows":n}, "production":{"n_batches":1,"seeds":[20261701]}}
    with open(os.path.join(FAKE, "%s_%s_biased_v1_manifest.json" % (st, side)), "w", encoding="utf-8") as f:
        json.dump(man, f)
    print("wrote", path, os.path.getsize(path))

write("nofsr", 0.0)
write("fsr", -5e-4)

K.BIAS_DIR = FAKE
R.K.BIAS_DIR = FAKE
K.BIAS_STATES[st] = {"label": K.REF_STATES[st]["label"],
                     "noFSR": [os.path.join(FAKE, st+"_nofsr_biased_v1.npz")],
                     "FSR": [os.path.join(FAKE, st+"_fsr_biased_v1.npz")],
                     "region": K.REF_STATES[st]["region"]}
out = K5.run_peaks_state(st, use_cache=True)
K.write_json(os.path.join(K.WORK, "K5_fake_ups1s.json"), out)
print("status", out["status"])
for side in ("noFSR","FSR"):
    s = out["sides"][side]
    print(side, "summary", json.dumps(s["summary"], ensure_ascii=False))
    print(side, "g4ok", s["summary"].get("g4_ok_cells"), "with_pull", s["summary"].get("g4_ok_cells_with_pull"))
    for c in s["cells"]:
        if c.get("g4_status") == "ok":
            print(side, c["label"], "status", c["status"], "n_eff_u", round(c["n_eff_unbiased"],1), "n_eff_b", round(c["n_eff_biased"],1),
                  "mu_pull_A", c["fits"]["modelA"]["pull"]["mu"].get("value"), "sig_pull_A", c["fits"]["modelA"]["pull"]["sigma"].get("value"))
