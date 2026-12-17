# -*- coding: utf-8 -*-
"""T8a-r V5.1: FSR kernel round-trip test on the fsr_v2 samples.

(a) own entry: every event of the Z sample (and J/psi, Upsilon(1S)) is pushed
    through FsrKernel.apply_entries with *its own* kernel entry, i.e. the entry
    the extractor computed from that same event.  The result must reproduce the
    post-radiation muons of the event (relative momentum difference <= 1e-6).
(b) random entry: the pre-radiation pair of each event is instead multiplied by
    a randomly drawn kernel entry from the same onium pT bin; the resulting
    dimuon mass distribution is compared with the sample's own post-radiation
    mass distribution (median, sigma68, KS).  The Z estimator
    (fit_poisson_data(counts, "z", background="exponential")) is fitted once to
    each of the two gen-level mass distributions (no B0).

Kernel entry order (verified in work/v2_tmp/inspect_kernel.py):
  * Z: kernel rows == z_fsr_v2.npz rows;
  * onia: per bin, the unbiased-sample rows (file order) followed by the
    biased-sample rows (file order).
"""
import json
import os
import sys
import time

import numpy as np
from scipy.stats import ks_2samp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "repo", "src"))

from otus_fastsim.truth.fsr_kernel import FsrKernel, STATE_KEYS, bins_of  # noqa: E402
from otus_fastsim.anchors.fit import WINDOWS, bin_centers, fit_poisson_data  # noqa: E402
from otus_fastsim.paths import sha256_file  # noqa: E402

SEED = 20261108
FSRDIR = os.path.join(ROOT, "work", "priors", "fsr_v2")
KERNEL = os.path.join(FSRDIR, "fsr_kernel_v1.npz")
OUTDIR = os.path.join(ROOT, "verify", "T8a-r")
OUT = os.path.join(OUTDIR, "V5_1_kernel_roundtrip.json")
CHUNK = 400_000
TOL = 1e-6
KS_N = 50_000

SAMPLES = [
    dict(name="z", state="23",
         files=["z_fsr_v2.npz"], per_bin_offset=False),
    dict(name="jpsi", state="443",
         files=["jpsi_fsr_v2.npz", "jpsi_bias_fsr_v2.npz"], per_bin_offset=True),
    dict(name="ups1s", state="553",
         files=["ups1s_fsr_v2.npz", "ups1s_bias_fsr_v2.npz"], per_bin_offset=True),
]

MU_KEYS = ("e", "px", "py", "pz")


def load_arrays(npz, prefix):
    return [np.asarray(npz["%s_%s" % (prefix, k)], dtype=np.float64) for k in MU_KEYS]


def wquantile(x, w, qs):
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    order = np.argsort(x)
    xs = x[order]
    cw = np.cumsum(w[order])
    tot = cw[-1]
    out = []
    for q in qs:
        idx = int(np.searchsorted(cw, q * tot))
        idx = min(max(idx, 0), xs.size - 1)
        out.append(float(xs[idx]))
    return out


def dist_stats(m, w):
    q = wquantile(m, w, [0.01, 0.05, 0.16, 0.5, 0.84, 0.95, 0.99])
    return dict(n=int(m.size), sumw=float(np.sum(w)),
                median=q[3], sigma68=float(0.5 * (q[4] - q[2])),
                q01=q[0], q05=q[1], q16=q[2], q84=q[4], q95=q[5], q99=q[6])


def ks_weighted(m0, w0, m1, w1, rng, tag):
    n0 = min(KS_N, m0.size)
    n1 = min(KS_N, m1.size)
    s0 = rng.choice(m0, size=n0, replace=True, p=w0 / w0.sum())
    s1 = rng.choice(m1, size=n1, replace=True, p=w1 / w1.sum())
    r = ks_2samp(s0, s1)
    return dict(stat=float(r.statistic), p=float(r.pvalue), n0=int(n0), n1=int(n1),
                method="weighted resampling (%d draws each), p indicative" % KS_N)


def kernel_block(kern, b):
    return np.column_stack([kern.bins[b][f] for f in
                            ("x1", "dth1", "dphi1", "x2", "dth2", "dphi2")])


def bootstrap_shift(m_post, m_rand, w, rng, n_boot=100):
    """Bootstrap the uncertainty of median_shift and sigma68_ratio (paired events)."""
    n = m_post.size
    shifts = np.empty(n_boot)
    ratios = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, size=n)
        s0 = dist_stats(m_post[idx], w[idx])
        s1 = dist_stats(m_rand[idx], w[idx])
        shifts[k] = s1["median"] - s0["median"]
        ratios[k] = s1["sigma68"] / s0["sigma68"]
    se = float(np.std(shifts, ddof=1))
    med = float(np.mean(shifts))
    return dict(n_boot=int(n_boot), median_shift_mean=med,
                median_shift_se=se,
                median_shift_over_se=float(med / se) if se > 0 else None,
                sigma68_ratio_mean=float(np.mean(ratios)),
                sigma68_ratio_se=float(np.std(ratios, ddof=1)))


def kernel_block(kern, b):
    return np.column_stack([kern.bins[b][f] for f in
                            ("x1", "dth1", "dphi1", "x2", "dth2", "dphi2")])


def process_sample(sample, kern, rng):
    name = sample["name"]
    files = [os.path.join(FSRDIR, f) for f in sample["files"]]
    t0 = time.time()
    kernel_blocks = [kernel_block(kern, b) for b in range(len(kern.bins))]
    kernel_weights = [kern.bins[b]["weight"] for b in range(len(kern.bins))]
    # ---- pass 1: own-entry application + collect post masses/weights/bin ----
    own_idx = []
    counts_prev = np.zeros(3, dtype=np.int64)
    file_n = []
    for path in files:
        with np.load(path, allow_pickle=False) as d:
            n = int(len(d["weight"]))
            bins = bins_of(np.asarray(d["onia_pt"], dtype=np.float64))
        file_n.append(n)
        if sample["per_bin_offset"]:
            idx = np.empty(n, dtype=np.int64)
            cnt = np.bincount(bins, minlength=3)
            for b in range(3):
                rows = np.flatnonzero(bins == b)
                idx[rows] = counts_prev[b] + np.arange(cnt[b], dtype=np.int64)
            counts_prev += cnt
        else:
            idx = np.arange(n, dtype=np.int64)
        own_idx.append(idx)
    nkern = [len(kern.bins[b]["weight"]) for b in range(len(kern.bins))]
    if sample["per_bin_offset"]:
        if list(counts_prev) != nkern:
            raise RuntimeError("%s: sample bin counts %s != kernel %s" % (name, counts_prev, nkern))
    elif int(np.sum(file_n)) != nkern[0]:
        raise RuntimeError("%s: sample rows %d != kernel %d" % (name, int(np.sum(file_n)), nkern[0]))

    m_post_parts, w_parts, b_parts, file_parts = [], [], [], []
    max_wdiff = 0.0
    max_rel_p = 0.0
    max_rel_e = 0.0
    rel_p_list = []
    rel_e_list = []
    n_bad_p = 0
    n_bad_e = 0
    n_checked = 0
    for fi, path in enumerate(files):
        with np.load(path, allow_pickle=False) as d:
            n = file_n[fi]
            bins = bins_of(np.asarray(d["onia_pt"], dtype=np.float64))
            w_all = np.asarray(d["weight"], dtype=np.float64)
            for lo in range(0, n, CHUNK):
                hi = min(n, lo + CHUNK)
                b1 = np.column_stack([np.asarray(d["b1_%s" % k], dtype=np.float64)[lo:hi] for k in MU_KEYS])
                b2 = np.column_stack([np.asarray(d["b2_%s" % k], dtype=np.float64)[lo:hi] for k in MU_KEYS])
                a1 = np.column_stack([np.asarray(d["a1_%s" % k], dtype=np.float64)[lo:hi] for k in MU_KEYS])
                a2 = np.column_stack([np.asarray(d["a2_%s" % k], dtype=np.float64)[lo:hi] for k in MU_KEYS])
                ii = own_idx[fi][lo:hi]
                ent = np.empty((hi - lo, 6))
                # the kernel dicts are split by bin, so gather the own entry of
                # each row from its own bin array.
                kw = np.empty(hi - lo)
                for b in np.unique(bins[lo:hi]):
                    sel = np.flatnonzero(bins[lo:hi] == b) + lo
                    sub = ii[sel - lo]
                    kb_bin = int(b) if sample["per_bin_offset"] else 0
                    ent[sel - lo] = kernel_blocks[kb_bin][sub]
                    kw[sel - lo] = kernel_weights[kb_bin][sub]
                max_wdiff = max(max_wdiff, float(np.max(np.abs(kw - w_all[lo:hi]))) if hi > lo else 0.0)
                o1, o2 = kern.apply_entries(b1, b2, ent)
                dp = np.linalg.norm(o1[:, 1:4] - a1[:, 1:4], axis=1) / np.maximum(
                    np.linalg.norm(a1[:, 1:4], axis=1), 1e-300)
                de = np.abs(o1[:, 0] - a1[:, 0]) / np.maximum(np.abs(a1[:, 0]), 1e-300)
                dp2 = np.linalg.norm(o2[:, 1:4] - a2[:, 1:4], axis=1) / np.maximum(
                    np.linalg.norm(a2[:, 1:4], axis=1), 1e-300)
                de2 = np.abs(o2[:, 0] - a2[:, 0]) / np.maximum(np.abs(a2[:, 0]), 1e-300)
                dp = np.maximum(dp, dp2)
                de = np.maximum(de, de2)
                max_rel_p = max(max_rel_p, float(np.max(dp)))
                max_rel_e = max(max_rel_e, float(np.max(de)))
                n_bad_p += int(np.count_nonzero(dp > TOL))
                n_bad_e += int(np.count_nonzero(de > TOL))
                rel_p_list.append(dp)
                rel_e_list.append(de)
                n_checked += hi - lo
                s = b1 + b2
                m_pre = np.sqrt(np.maximum(s[:, 0] ** 2 - np.sum(s[:, 1:4] ** 2, axis=1), 0.0))
                s = a1 + a2
                m_post_parts.append(np.sqrt(np.maximum(s[:, 0] ** 2 - np.sum(s[:, 1:4] ** 2, axis=1), 0.0)))
                w_parts.append(w_all[lo:hi])
                b_parts.append(bins[lo:hi])
                file_parts.append(np.full(hi - lo, fi, dtype=np.int8))
    m_post = np.concatenate(m_post_parts)
    w = np.concatenate(w_parts)
    m_bin = np.concatenate(b_parts)
    file_id = np.concatenate(file_parts)
    rel_p = np.concatenate(rel_p_list)
    rel_e = np.concatenate(rel_e_list)

    own = dict(
        n_events=int(m_post.size), n_checked=int(n_checked),
        max_rel_p=max_rel_p, max_rel_e=max_rel_e,
        p999_rel_p=float(np.percentile(rel_p, 99.9)),
        median_rel_p=float(np.median(rel_p)),
        n_over_tol_p=int(n_bad_p), n_over_tol_e=int(n_bad_e),
        max_abs_weight_diff=float(max_wdiff), tol=TOL,
        passed=bool(n_bad_p == 0 and n_bad_e == 0),
        note="own kernel entry recomputed from the same event; relative difference vs the stored post-radiation muons",
    )
    del rel_p, rel_e

    # ---- pass 2: random entries from the same pT bin ----
    m_rand_parts = []
    for fi, path in enumerate(files):
        with np.load(path, allow_pickle=False) as d:
            n = file_n[fi]
            bins = bins_of(np.asarray(d["onia_pt"], dtype=np.float64))
            for lo in range(0, n, CHUNK):
                hi = min(n, lo + CHUNK)
                b1 = np.column_stack([np.asarray(d["b1_%s" % k], dtype=np.float64)[lo:hi] for k in MU_KEYS])
                b2 = np.column_stack([np.asarray(d["b2_%s" % k], dtype=np.float64)[lo:hi] for k in MU_KEYS])
                bb = bins[lo:hi] if sample["per_bin_offset"] else np.zeros(hi - lo, dtype=np.int64)
                ent = np.empty((hi - lo, 6))
                for b in np.unique(bb):
                    sel = np.flatnonzero(bb == b)
                    c = nkern[int(b)]
                    take = (rng.random(sel.size) * c).astype(np.int64)
                    take = np.minimum(take, c - 1)
                    ent[sel] = kernel_blocks[int(b)][take]
                o1, o2 = kern.apply_entries(b1, b2, ent)
                s = o1 + o2
                m_rand_parts.append(np.sqrt(np.maximum(s[:, 0] ** 2 - np.sum(s[:, 1:4] ** 2, axis=1), 0.0)))
    m_rand = np.concatenate(m_rand_parts)

    # ---- comparisons ----
    krng = np.random.default_rng(SEED + 1)
    stats_post = dist_stats(m_post, w)
    stats_rand = dist_stats(m_rand, w)
    res = dict(
        own_entry=own,
        random_entry=dict(
            dist_post=stats_post, dist_random=stats_rand,
            median_shift=float(stats_rand["median"] - stats_post["median"]),
            sigma68_ratio=float(stats_rand["sigma68"] / stats_post["sigma68"]),
            ks_all=ks_weighted(m_post, w, m_rand, w, krng, name),
            bootstrap=bootstrap_shift(m_post, m_rand, w, np.random.default_rng(SEED + 2)),
        ),
        sample=dict(files=sample["files"], n_events=int(m_post.size),
                    sumw=float(np.sum(w)), n_by_pt_bin=[int(np.count_nonzero(m_bin == b)) for b in range(3)]),
    )
    # unbiased-only cross-check (weights exactly 1) for the onia samples
    if len(files) > 1:
        m0 = m_post[file_id == 0]
        r0 = m_rand[file_id == 0]
        w0 = w[file_id == 0]
        rr = ks_2samp(m0, r0)
        res["random_entry"]["unbiased_only"] = dict(
            dist_post=dist_stats(m0, w0), dist_random=dist_stats(r0, w0),
            ks=dict(stat=float(rr.statistic), p=float(rr.pvalue),
                    method="unweighted ks_2samp on the unbiased sample (weights == 1)"))

    # Z estimator fits (gen level, no B0)
    if name == "z":
        lo, hi, width = WINDOWS["z"]
        edges = lo + width * np.arange(int(round((hi - lo) / width)) + 1)
        fits = {}
        for tag, m in (("post", m_post), ("random", m_rand)):
            counts, _ = np.histogram(m, bins=edges)
            r = fit_poisson_data(counts, "z", background="exponential")
            fits[tag] = r.as_dict()
            fits[tag]["counts_sum"] = float(counts.sum())
            print("  z fit %s: mu=%.4f sigma=%.4f chi2/ndf=%.2f converged=%s"
                  % (tag, r.params[1], r.params[2], r.chi2_ndf, r.converged), flush=True)
        res["z_estimator_fits"] = dict(
            estimator="fit_poisson_data(counts, 'z', background='exponential')",
            post=fits["post"], random=fits["random"],
            delta_mu=float(fits["random"]["params"]["mu"] - fits["post"]["params"]["mu"]),
            delta_sigma=float(fits["random"]["params"]["sigma"] - fits["post"]["params"]["sigma"]),
        )
    res["wall_s"] = float(time.time() - t0)
    print("%-6s n=%d own max_rel_p=%.3e bad=%d | rand med shift=%.2e sigma68 ratio=%.4f KS=%.3f p=%.3g wall=%.1fs"
          % (name, m_post.size, max_rel_p, n_bad_p,
             res["random_entry"]["median_shift"], res["random_entry"]["sigma68_ratio"],
             res["random_entry"]["ks_all"]["stat"], res["random_entry"]["ks_all"]["p"], res["wall_s"]), flush=True)
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="z,jpsi,ups1s",
                    help="comma separated subset of z,jpsi,ups1s (debugging)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    wanted = [s.strip() for s in args.samples.split(",") if s.strip()]
    t0 = time.time()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    rng = np.random.default_rng(SEED)
    out = dict(
        meta=dict(
            task="T8a-r V5.1", written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            seed=SEED, rng="numpy default_rng",
            kernel=dict(path=os.path.relpath(KERNEL, ROOT).replace(os.sep, "/"),
                        sha256=sha256_file(KERNEL)),
            method=dict(
                own_entry="per-event kernel entry computed by the extractor for the same event, applied with FsrKernel.apply_entries(mu1=b1, mu2=b2)",
                random_entry="entries drawn uniformly from the same onium pT bin of the nominal kernel; mass distributions weighted by the sample event weight",
                ks="weighted resampling (50000 draws each), p indicative; unbiased-only subsample uses raw ks_2samp",
                z_fit="gen-level Z estimator fit_poisson_data(counts,'z',background='exponential') on the post and random mass distributions (no B0)",
            ),
        ),
        conclusion={},
    )
    samples = [s for s in SAMPLES if s["name"] in wanted]
    if not samples:
        raise SystemExit("no sample selected")
    for sample in samples:
        print("== %s" % sample["name"], flush=True)
        kern = FsrKernel.load(KERNEL, state=STATE_KEYS[sample["name"]], variant="nominal")
        out[sample["name"]] = process_sample(sample, kern, rng)

    ok_own = all(out[s["name"]]["own_entry"]["passed"] for s in samples)
    out["conclusion"]["own_entry_passed"] = bool(ok_own)
    out["conclusion"]["criterion"] = "every event: max relative momentum and energy difference vs the stored post-radiation muons <= 1e-6"
    out["conclusion"]["wall_s"] = float(time.time() - t0)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("wrote %s (%.1f MB, wall %.1fs)" % (args.out, os.path.getsize(args.out) / 1e6, time.time() - t0), flush=True)
    print("own_entry_passed=%s" % ok_own, flush=True)


if __name__ == "__main__":
    main()
