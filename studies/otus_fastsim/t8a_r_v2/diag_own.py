import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "repo", "src"))
from otus_fastsim.truth.fsr_kernel import FsrKernel, bins_of
FSRDIR = os.path.join(ROOT, "work", "priors", "fsr_v2")
KERNEL = os.path.join(FSRDIR, "fsr_kernel_v1.npz")
MU = ("e","px","py","pz")
files = ["jpsi_fsr_v2.npz", "jpsi_bias_fsr_v2.npz"]
kern = FsrKernel.load(KERNEL, state="jpsi")
kblocks = [np.column_stack([kern.bins[b][f] for f in ("x1","dth1","dphi1","x2","dth2","dphi2")]) for b in range(3)]
counts_prev = np.zeros(3, np.int64); rows = []
for fi, fn in enumerate(files):
    with np.load(os.path.join(FSRDIR, fn), allow_pickle=False) as d:
        n = len(d["weight"]); bins = bins_of(np.asarray(d["onia_pt"], float))
        idx = np.empty(n, np.int64); cnt = np.bincount(bins, minlength=3)
        for b in range(3):
            r = np.flatnonzero(bins==b); idx[r] = counts_prev[b] + np.arange(cnt[b])
        counts_prev += cnt
        for lo in range(0, n, 400000):
            hi = min(n, lo+400000)
            b1 = np.column_stack([np.asarray(d["b1_"+k], float)[lo:hi] for k in MU])
            b2 = np.column_stack([np.asarray(d["b2_"+k], float)[lo:hi] for k in MU])
            a1 = np.column_stack([np.asarray(d["a1_"+k], float)[lo:hi] for k in MU])
            a2 = np.column_stack([np.asarray(d["a2_"+k], float)[lo:hi] for k in MU])
            ii = idx[lo:hi]; ent = np.empty((hi-lo,6))
            for b in np.unique(bins[lo:hi]):
                sel = np.flatnonzero(bins[lo:hi]==b); ent[sel] = kblocks[int(b)][ii[sel]]
            o1, o2 = kern.apply_entries(b1, b2, ent)
            dp = np.maximum(np.linalg.norm(o1[:,1:4]-a1[:,1:4],axis=1)/np.maximum(np.linalg.norm(a1[:,1:4],axis=1),1e-300),
                            np.linalg.norm(o2[:,1:4]-a2[:,1:4],axis=1)/np.maximum(np.linalg.norm(a2[:,1:4],axis=1),1e-300))
            bad = np.flatnonzero(dp > 1e-6)
            for j in bad:
                gi = lo + j
                rows.append(dict(file=fn, row=int(gi), file_idx=fi, rel=float(dp[j]),
                                 onia_pt=float(d["onia_pt"][gi]), onia_y=float(d["onia_y"][gi]),
                                 b1_y=float(d["b1_y"][gi]), b2_y=float(d["b2_y"][gi]),
                                 b1_pt=float(d["b1_pt"][gi]), b2_pt=float(d["b2_pt"][gi]),
                                 a1_pt=float(d["a1_pt"][gi]), a2_pt=float(d["a2_pt"][gi]),
                                 w=float(d["weight"][gi]), ng1=int(d["ng1"][gi]), ng2=int(d["ng2"][gi]),
                                 ent=[float(x) for x in ent[j]],
                                 b1=[float(x) for x in b1[j]], b2=[float(x) for x in b2[j]],
                                 a1=[float(x) for x in a1[j]], a2=[float(x) for x in a2[j]],
                                 o1=[float(x) for x in o1[j]], o2=[float(x) for x in o2[j]]))
print("bad rows:", len(rows))
rows.sort(key=lambda r: -r["rel"])
for r in rows[:12]:
    print(json.dumps(r) if False else r)
