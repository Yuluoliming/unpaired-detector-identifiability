import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "repo", "src"))
from otus_fastsim.truth.fsr_kernel import FsrKernel, bins_of
FSRDIR = os.path.join(ROOT, "work", "priors", "fsr_v2")
KERNEL = os.path.join(FSRDIR, "fsr_kernel_v1.npz")
MU = ("e","px","py","pz")
for state, files in (("jpsi", ["jpsi_fsr_v2.npz", "jpsi_bias_fsr_v2.npz"]),
                     ("ups1s", ["ups1s_fsr_v2.npz", "ups1s_bias_fsr_v2.npz"]),
                     ("z", ["z_fsr_v2.npz"])):
    kern = FsrKernel.load(KERNEL, state=state)
    nb = len(kern.bins)
    kblocks = [np.column_stack([kern.bins[b][f] for f in ("x1","dth1","dphi1","x2","dth2","dphi2")]) for b in range(nb)]
    counts_prev = np.zeros(3, np.int64)
    bad_info = []
    max_abs = 0.0; max_rel_fixed = 0.0; max_rel_hi = 0.0; n_hi = 0
    max_abs_fixed = 0.0
    for fi, fn in enumerate(files):
        with np.load(os.path.join(FSRDIR, fn), allow_pickle=False) as d:
            n = len(d["weight"]); bins = bins_of(np.asarray(d["onia_pt"], float))
            if nb == 3:
                idx = np.empty(n, np.int64); cnt = np.bincount(bins, minlength=3)
                for b in range(3):
                    r = np.flatnonzero(bins==b); idx[r] = counts_prev[b] + np.arange(cnt[b])
                counts_prev += cnt
            else:
                idx = np.arange(n); bins = np.zeros(n, np.int64)
            for lo in range(0, n, 400000):
                hi = min(n, lo+400000)
                b1 = np.column_stack([np.asarray(d["b1_"+k], float)[lo:hi] for k in MU])
                b2 = np.column_stack([np.asarray(d["b2_"+k], float)[lo:hi] for k in MU])
                a1 = np.column_stack([np.asarray(d["a1_"+k], float)[lo:hi] for k in MU])
                a2 = np.column_stack([np.asarray(d["a2_"+k], float)[lo:hi] for k in MU])
                ii = idx[lo:hi]; ent = np.empty((hi-lo,6))
                bb = bins[lo:hi] if nb==3 else np.zeros(hi-lo, np.int64)
                for b in np.unique(bb):
                    sel = np.flatnonzero(bb==b); kb_bin = int(b) if nb==3 else 0
                    ent[sel] = kblocks[kb_bin][ii[sel]]
                o1, o2 = kern.apply_entries(b1, b2, ent)
                # clamp spurious tiny dtheta
                ent2 = ent.copy()
                ent2[:,1] = np.where(ent2[:,1] < 1e-6, 0.0, ent2[:,1])
                ent2[:,4] = np.where(ent2[:,4] < 1e-6, 0.0, ent2[:,4])
                p1, p2 = kern.apply_entries(b1, b2, ent2)
                for name, o, a, pf in (("1", o1, a1, p1), ("2", o2, a2, p2)):
                    dp = np.linalg.norm(o[:,1:4]-a[:,1:4], axis=1)
                    pa = np.linalg.norm(a[:,1:4], axis=1)
                    rel = dp/np.maximum(pa, 1e-300)
                    max_abs = max(max_abs, float(dp.max()))
                    hi_mask = pa > 0.1
                    n_hi += int(hi_mask.sum())
                    if np.any(hi_mask): max_rel_hi = max(max_rel_hi, float(rel[hi_mask].max()))
                    bad = np.flatnonzero(rel > 1e-6)
                    for j in bad:
                        bad_info.append((state, fn, int(lo+j), float(rel[j]), float(pa[j]),
                                         float(ent[j, 0 if name=="1" else 3]),
                                         float(ent[j, 1 if name=="1" else 4]),
                                         float(ent[j, 2 if name=="1" else 5])))
                    dpf = np.linalg.norm(pf[:,1:4]-a[:,1:4], axis=1)
                    relf = dpf/np.maximum(pa, 1e-300)
                    max_abs_fixed = max(max_abs_fixed, float(dpf.max()))
                    max_rel_fixed = max(max_rel_fixed, float(relf.max()))
    print(state, "bad:", len(bad_info), "max_abs_dp=%.3e GeV" % max_abs,
          "max_rel_|p|>0.1=%.3e (n=%d)" % (max_rel_hi, n_hi),
          "after clamp dth<1e-6: max_rel=%.3e max_abs=%.3e" % (max_rel_fixed, max_abs_fixed))
    for b in bad_info[:12]:
        print("  ", b)
