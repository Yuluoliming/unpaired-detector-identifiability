# -*- coding: utf-8 -*-
"""Probe: batch-level paired bootstrap of the K6 fit, timing + error scale."""
import os, sys, time, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "code"))
import t4c_k6_common as K
import t4c_k6_run as R
import t4b_g4_common as C

FAKE = os.path.join(HERE, "fake_lowstat")
STATE = "jpsi"
K.BIAS_DIR = FAKE
R.K.BIAS_DIR = FAKE
K.BIAS_STATES[STATE] = {"label": "J/psi",
    "noFSR": [os.path.join(FAKE, "jpsi_nofsr_biased_v1.npz")],
    "FSR": [os.path.join(FAKE, "jpsi_fsr_biased_v1.npz")],
    "region": K.REF_STATES[STATE]["region"]}
spec = K.REF_STATES[STATE]["region"]
den = R.prepare_side(STATE, "biased", "noFSR")
num = R.prepare_side(STATE, "biased", "FSR")
bs_den = R.batch_setup(den); bs_alt = R.batch_setup(num)
pairs = R.pair_map(bs_den, bs_alt)
print("pairs", len(pairs))
nb = len(spec["m_edges"]) - 1
edges = spec["m_edges"]


def batch_hists(sd, idx, blocks, pair_idx):
    im = np.searchsorted(edges, sd["m_reco"][idx], side="right") - 1
    ok = (im >= 0) & (im < nb)
    im = im[ok]
    pos = np.flatnonzero(ok)
    w = sd["w"][idx][pos]
    H = np.zeros((len(pair_idx), nb), dtype=np.float64)
    S = np.zeros((len(pair_idx), nb), dtype=np.float64)
    for k, ib in enumerate(pair_idx):
        b = blocks[ib]
        lo = np.searchsorted(idx, b["start"], side="left")
        hi = np.searchsorted(idx, b["end"], side="left")
        # positions within the cell subset: need mapping from idx positions to pos
        # simpler: build by masks
        sel = (idx >= b["start"]) & (idx < b["end"])
        h = np.bincount(im[sel], weights=w[sel], minlength=nb)
        s2 = np.bincount(im[sel], weights=w[sel] * w[sel], minlength=nb)
        H[k] = h
        S[k] = h * h if False else s2
    return H, S


t_all = time.time()
idx_den = R.cell_index_map(den)
idx_alt = R.cell_index_map(num)
rng = np.random.default_rng(20261108)
B = 30
out = {}
for ie, ip in R.CELLS:
    ci = ie * 5 + ip
    bd = K.hist_w(den["m_reco"][idx_den[ci]], den["w"][idx_den[ci]], spec)
    ba = K.hist_w(num["m_reco"][idx_alt[ci]], num["w"][idx_alt[ci]], spec)
    wsd = K.window_stats(bd[0], bd[1], spec)
    wsa = K.window_stats(ba[0], ba[1], spec)
    if min(wsd["n_eff"], wsa["n_eff"]) < 200:
        continue
    t0 = time.time()
    pd = [p[1] for p in pairs]
    pa = [p[2] for p in pairs]
    Hd, Sd = batch_hists(den, idx_den[ci], bs_den["blocks"], pd)
    Ha, Sa = batch_hists(num, idx_alt[ci], bs_alt["blocks"], pa)
    t_hist = time.time() - t0
    vals = {m: {"mu": [], "sigma": []} for m in R.MODELS}
    nfail = 0
    for _b in range(B):
        pick = rng.integers(0, len(pairs), len(pairs))
        hd = Hd[pick].sum(0); sd2 = Sd[pick].sum(0)
        ha = Ha[pick].sum(0); sa2 = Sa[pick].sum(0)
        wd = K.window_stats(hd, sd2, spec)
        wa = K.window_stats(ha, sa2, spec)
        for m in R.MODELS:
            fd = K.fit_w(hd, spec, m, "boot_d", wd)
            fa = K.fit_w(ha, spec, m, "boot_a", wa)
            for key in ("mu", "sigma"):
                d = K.delta(fa, fd, key)
                vals[m][key].append(None if d is None else d["value"])
                if d is None:
                    nfail += 1
    rec = {"n_eff": [wsd["n_eff"], wsa["n_eff"]], "t_hist_s": round(t_hist, 2),
           "t_boot_s": round(time.time() - t0 - t_hist, 2), "nfail_scalars": nfail,
           "models": {}}
    for m in R.MODELS:
        rec["models"][m] = {}
        for key in ("mu", "sigma"):
            v = [x for x in vals[m][key] if x is not None]
            rec["models"][m][key] = {"n_ok": len(v),
                                     "mean": float(np.mean(v)) if v else None,
                                     "std": float(np.std(v, ddof=1)) if len(v) > 1 else None}
    out["e%dp%d" % (ie, ip)] = rec
    print("e%dp%d n_eff=%.0f/%.0f  t_hist=%.1fs t_boot=%.1fs A dmu std=%s dsigma std=%s"
          % (ie, ip, wsd["n_eff"], wsa["n_eff"], t_hist, rec["t_boot_s"],
             rec["models"]["modelA"]["mu"]["std"], rec["models"]["modelA"]["sigma"]["std"]))
print("TOTAL %.1fs for %d cells, B=%d" % (time.time() - t_all, len(out), B))
with open(os.path.join(HERE, "probe_bootstrap.json"), "w") as f:
    json.dump(out, f, indent=2)
