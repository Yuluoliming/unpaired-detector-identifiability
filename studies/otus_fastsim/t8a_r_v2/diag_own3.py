import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "repo", "src"))
from otus_fastsim.truth.fsr_kernel import FsrKernel, bins_of
FSRDIR = os.path.join(ROOT, "work", "priors", "fsr_v2")
KERNEL = os.path.join(FSRDIR, "fsr_kernel_v1.npz")
FIELDS = ("x1","dth1","dphi1","x2","dth2","dphi2")

def rest_p(pa, pb):
    # pa,pb four-vectors (E,px,py,pz); return |p*| for pa in the pair rest frame
    P = pa + pb
    M = np.sqrt(max(P[0]**2 - P[1]**2 - P[2]**2 - P[3]**2, 0.0))
    beta = P[1:4] / P[0]
    b2 = float(beta @ beta)
    gamma = 1.0 / np.sqrt(1.0 - b2)
    # boost pa into pair rest frame (inverse boost)
    bp = float(beta @ pa[1:4])
    ps = pa[1:4] + ((gamma - 1.0) * bp / b2 - gamma * pa[0]) * beta
    return float(np.linalg.norm(ps))

out = {}
for state, files in (("jpsi", ["jpsi_fsr_v2.npz", "jpsi_bias_fsr_v2.npz"]),
                     ("ups1s", ["ups1s_fsr_v2.npz", "ups1s_bias_fsr_v2.npz"]),
                     ("z", ["z_fsr_v2.npz"])):
    kern = FsrKernel.load(KERNEL, state=state)
    nb = len(kern.bins)
    kblocks = [np.column_stack([kern.bins[b][f] for f in FIELDS]) for b in range(nb)]
    counts_prev = np.zeros(3, np.int64); bad = []; n_mu = 0
    for fn in files:
        with np.load(os.path.join(FSRDIR, fn), allow_pickle=False) as d:
            n = len(d["weight"]); bins = bins_of(np.asarray(d["onia_pt"], float))
            idx = np.empty(n, np.int64)
            if nb == 3:
                cnt = np.bincount(bins, minlength=3)
                for b in range(3):
                    r = np.flatnonzero(bins==b); idx[r] = counts_prev[b] + np.arange(cnt[b])
                counts_prev += cnt
            else:
                idx = np.arange(n); bins = np.zeros(n, np.int64)
            for lo in range(0, n, 400000):
                hi = min(n, lo+400000)
                b1 = np.column_stack([np.asarray(d["b1_"+k], float)[lo:hi] for k in ("e","px","py","pz")])
                b2 = np.column_stack([np.asarray(d["b2_"+k], float)[lo:hi] for k in ("e","px","py","pz")])
                a1 = np.column_stack([np.asarray(d["a1_"+k], float)[lo:hi] for k in ("e","px","py","pz")])
                a2 = np.column_stack([np.asarray(d["a2_"+k], float)[lo:hi] for k in ("e","px","py","pz")])
                ent = np.empty((hi-lo,6)); bb = bins[lo:hi] if nb==3 else np.zeros(hi-lo, np.int64)
                for b in np.unique(bb):
                    sel = np.flatnonzero(bb==b)
                    ent[sel] = kblocks[int(b)][idx[lo:hi][sel]]
                o1, o2 = kern.apply_entries(b1, b2, ent)
                n_mu += 2*(hi-lo)
                for mi, (o, a, b) in ((1, (o1, a1, b1)), (2, (o2, a2, b2))):
                    dp = np.linalg.norm(o[:,1:4]-a[:,1:4], axis=1)
                    pa = np.linalg.norm(a[:,1:4], axis=1)
                    rel = dp/np.maximum(pa, 1e-300)
                    j = np.flatnonzero(rel > 1e-6)
                    for jj in j:
                        i = lo + jj
                        ps = rest_p(b[jj], (b2[jj] if mi==1 else b1[jj]))
                        bad.append(dict(file=fn, row=int(i), mu=mi, rel=float(rel[jj]), dp=float(dp[jj]),
                                        p_after=float(pa[jj]), pstar_pre=ps,
                                        x=float(ent[jj, 0 if mi==1 else 3]),
                                        dth=float(ent[jj, 1 if mi==1 else 4]),
                                        dphi=float(ent[jj, 2 if mi==1 else 5])))
    out[state] = dict(n_mu=int(n_mu), n_bad=len(bad),
                      max_rel=float(max((b["rel"] for b in bad), default=0.0)),
                      max_dp=float(max((b["dp"] for b in bad), default=0.0)),
                      p_after_range=[float(min((b["p_after"] for b in bad), default=0.0)),
                                     float(max((b["p_after"] for b in bad), default=0.0))],
                      bad=bad[:25])
print(json.dumps(out, indent=1))
