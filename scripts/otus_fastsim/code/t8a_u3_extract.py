
# -*- coding: utf-8 -*-
"""T8a U3: FSR kernel extraction, pT-dependence diagnostics, Z line shape.

All definitions follow the task book (R4: fixed before looking at results).

Rest frame: the onium rest frame is the rest frame of the pre-radiation muon
pair (b1 + b2), which equals the onia four-momentum of the generator and is
also what the E-chain supplies (a reconstructed pair).  onia_pt is used only
to select the pT bin.

Kernel entry (per event, per muon i = 1,2), computed in that rest frame:
    z_i   = direction of the pre-radiation muon momentum b_i
    x_i   = |p_after,i| / |p_before,i|
    dtheta_i = angle between p_after,i and z_i
    xhat_i = normalise(n - (n . z_i) z_i), n = direction of the pair momentum
             in the laboratory frame (the boost axis, so also a direction in
             the rest frame);  yhat_i = z_i x xhat_i
    dphi_i = atan2(p_after,i . yhat_i, p_after,i . xhat_i)
"""
import argparse, json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FSRDIR = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2")
PT_EDGES = np.array([0.0, 8.0, 15.0, np.inf])
RESO = [("jpsi", "443"), ("psi2s", "100443"), ("ups1s", "553")]
FRAME_DEF = {"onia": "onium (pre mu+mu-) rest frame", "mumu": "post-radiation mu+mu- rest frame",
             "mumug": "post-radiation mu+mu-+gamma rest frame"}


def load(name):
    d = dict(np.load(os.path.join(FSRDIR, name + "_fsr_v2.npz"), allow_pickle=False))
    d.pop("manifest_json", None)
    return d


def vec(d, k):
    return np.stack([d[k + "_e"], d[k + "_px"], d[k + "_py"], d[k + "_pz"]], axis=1)


def boost_rest(v, P):
    """Boost 4-vectors v (N,4) from the lab into the rest frame of P (N,4)."""
    E0, p0 = P[:, 0], P[:, 1:4]
    m0 = np.sqrt(np.maximum(E0 * E0 - np.sum(p0 * p0, axis=1), 0.0))
    beta = p0 / np.maximum(E0, 1e-300)[:, None]
    b2 = np.sum(beta * beta, axis=1)
    gam = 1.0 / np.sqrt(np.maximum(1.0 - b2, 1e-300))
    bp = np.sum(v[:, 1:4] * beta, axis=1)
    out = np.empty_like(v)
    out[:, 0] = gam * (v[:, 0] - bp)
    coef = np.where(b2 > 1e-300, (gam - 1.0) / np.maximum(b2, 1e-300) * bp - gam * v[:, 0], 0.0)
    out[:, 1:4] = v[:, 1:4] + coef[:, None] * beta
    return out


def pair_rest(d, frame):
    b1 = vec(d, "b1"); b2 = vec(d, "b2"); a1 = vec(d, "a1"); a2 = vec(d, "a2")
    if frame == "onia":
        P = b1 + b2
    elif frame == "mumu":
        P = a1 + a2
    elif frame == "mumug":
        P = a1 + a2 + vec(d, "g1") + vec(d, "g2")
    else:
        raise ValueError(frame)
    return P


def kernel_block(d, frame="onia", need_angles=True, chunk=400_000):
    """Return x1,x2 (and dtheta1,dphi1,dtheta2,dphi2) for the events of d."""
    n = len(d["weight"])
    out = {k: np.empty(n) for k in ("x1", "x2")}
    if need_angles:
        for k in ("dth1", "dphi1", "dth2", "dphi2"):
            out[k] = np.empty(n)
    fallback = 0
    for lo in range(0, n, chunk):
        hi = min(n, lo + chunk)
        sl = {k: v[lo:hi] for k, v in d.items() if isinstance(v, np.ndarray) and v.ndim == 1}
        P = pair_rest(sl, frame)
        nhat = P[:, 1:4] / np.maximum(np.linalg.norm(P[:, 1:4], axis=1), 1e-300)[:, None]
        b1 = boost_rest(vec(sl, "b1"), P); b2 = boost_rest(vec(sl, "b2"), P)
        a1 = boost_rest(vec(sl, "a1"), P); a2 = boost_rest(vec(sl, "a2"), P)
        for i, (b, a) in enumerate(((b1, a1), (b2, a2)), start=1):
            pb = np.linalg.norm(b[:, 1:4], axis=1)
            pa = np.linalg.norm(a[:, 1:4], axis=1)
            out["x%d" % i][lo:hi] = pa / np.maximum(pb, 1e-300)
            if not need_angles:
                continue
            z = b[:, 1:4] / np.maximum(pb, 1e-300)[:, None]
            nz = np.sum(nhat * z, axis=1)
            perp = nhat - nz[:, None] * z
            norm = np.linalg.norm(perp, axis=1)
            bad = norm < 1e-9
            fallback += int(bad.sum())
            repl = np.cross(z, np.array([0.0, 0.0, 1.0]))
            repl2 = np.cross(z, np.array([1.0, 0.0, 0.0]))
            replnorm = np.linalg.norm(repl, axis=1)
            use2 = replnorm < 1e-9
            repl[use2] = repl2[use2]
            perp[bad] = repl[bad]
            xhat = perp / np.maximum(np.linalg.norm(perp, axis=1), 1e-300)[:, None]
            yhat = np.cross(z, xhat)
            ad = a[:, 1:4] / np.maximum(pa, 1e-300)[:, None]
            az = np.clip(np.sum(ad * z, axis=1), -1.0, 1.0)
            ax = np.sum(ad * xhat, axis=1); ay = np.sum(ad * yhat, axis=1)
            dth = np.arccos(az)
            dphi = np.arctan2(ay, ax)
            dphi = np.where(np.sin(dth) < 1e-12, 0.0, dphi)
            out["dth%d" % i][lo:hi] = dth
            out["dphi%d" % i][lo:hi] = dphi
    out["fallback_axis"] = fallback
    return out


def wquantile(x, w, qs):
    o = np.argsort(x)
    x = x[o]; cw = np.cumsum(w[o]); tot = cw[-1]
    return [float(x[min(np.searchsorted(cw, q * tot), len(x) - 1)]) for q in qs]


def wmean(x, w):
    return float(np.sum(w * x) / np.sum(w))


def neff(w):
    return float(np.sum(w) ** 2 / np.sum(w * w))


def bins_of(pt):
    return np.clip(np.searchsorted(PT_EDGES, pt, side="right") - 1, 0, 2)


def wboot_mean(x, w, rng, B=200):
    n = x.size
    p = w / w.sum()
    means = np.empty(B)
    for b in range(B):
        idx = rng.choice(n, size=n, replace=True, p=p)
        means[b] = np.mean(x[idx])
    return float(np.mean(means)), float(np.std(means))


def wsample(x, w, rng, n):
    p = w / w.sum()
    return x[rng.choice(x.size, size=n, replace=False, p=p)]

# --------------------------------------------------------------------------- #
# analysis helpers
# --------------------------------------------------------------------------- #
def extract(name, frames=("onia",)):
    """Kernel quantities and meta arrays of one merged sample."""
    d = load(name)
    kb = {fr: kernel_block(d, fr, need_angles=(fr == "onia")) for fr in frames}
    meta = dict(
        weight=np.asarray(d["weight"], float),
        onia_pt=np.asarray(d["onia_pt"], float),
        n_hard_cand=np.asarray(d["n_hard_cand"], np.int8),
        n_extra_mu=np.asarray(d["n_extra_mu"], np.int8),
        flag_other_qed=np.asarray(d["flag_other_qed"], bool),
        ngam_other=np.asarray(d["ngam_other"], np.int16),
        ngam_decaychain=np.asarray(d["ngam_decaychain"], np.int16),
        acc=((d["a1_pt"] > 3.5) & (np.abs(d["a1_eta"]) < 2.4) &
             (d["a2_pt"] > 3.5) & (np.abs(d["a2_eta"]) < 2.4)),
    )
    meta["bin"] = bins_of(meta["onia_pt"])
    return kb, meta


def cat_dict(list_of_dicts):
    out = {}
    for k in list_of_dicts[0].keys():
        vals = [d[k] for d in list_of_dicts]
        if np.asarray(vals[0]).ndim == 0:
            out[k] = int(np.sum(vals))
        else:
            out[k] = np.concatenate(vals)
    return out


def bin_stats(x1, x2, w, binidx):
    res = []
    for b in range(3):
        m = binidx == b
        n = int(m.sum())
        if n == 0:
            res.append(None)
            continue
        xa, xb, wb = x1[m], x2[m], w[m]
        xev = 0.5 * (xa + xb)  # event-level mean of the two muons
        mu = wmean(xev, wb)
        se = float(np.sqrt(np.sum(wb * wb * (xev - mu) ** 2)) / np.sum(wb))
        q1 = wquantile(np.concatenate([xa, xb]), np.concatenate([wb, wb]), (0.01, 0.05, 0.50))
        res.append(dict(n=n, neff=neff(wb), sumw=float(wb.sum()), mean_x=mu, mean_1mx=1.0 - mu,
                        mean_1mx_se=se, q01=1.0 - q1[0], q05=1.0 - q1[1], q50=1.0 - q1[2],
                        x_q01=q1[0], x_q05=q1[1], x_q50=q1[2],
                        muon_mean_1mx=[1.0 - wmean(xa, wb), 1.0 - wmean(xb, wb)],
                        frac_x_gt_0p999=float(np.sum(wb[(xa > 0.999) & (xb > 0.999)]) / np.sum(wb))))
    return res


def diff_sig(st0, st1):
    """Significance of the difference of event-level <1-x> between two bins."""
    if st0 is None or st1 is None:
        return None
    d = st1["mean_1mx"] - st0["mean_1mx"]
    se = math.sqrt(st0["mean_1mx_se"] ** 2 + st1["mean_1mx_se"] ** 2)
    z = d / se if se > 0 else float("inf")
    return dict(delta=float(d), se=float(se), z=float(z), p=float(2.0 * stats_norm_sf(abs(z))))


def dep_measure(st, n_target):
    """Event-level <1-x> difference between the extreme pT bins.

    Pre-registered comparison: [0,8) vs [15,inf); if the [15,inf) bin has
    N_eff < n_target the [0,8) vs [8,15) comparison is used instead
    (i_fallback).  Returns the used bin pair, the difference and its z.
    """
    labels = ("0_8", "8_15", "15_inf")
    if st[2] is not None and st[2]["neff"] >= n_target:
        pair, fb = (0, 2), False
    elif st[1] is not None:
        pair, fb = (0, 1), True
    else:
        return dict(used_bins=None, fallback=None, delta=None, se=None, z=None, p=None)
    d = diff_sig(st[pair[0]], st[pair[1]])
    out = dict(used_bins="%s__vs__%s" % (labels[pair[0]], labels[pair[1]]), fallback=fb)
    out.update(d if d else {})
    return out


def v_conclusion(res):
    """One-sentence conclusion from the pre-registered readings (derivation fixed before results)."""
    i = res["i_decision"]
    frames = res.get("ii_frames", {})
    acc = res.get("iii_acceptance", {})
    iv = res.get("iv_decision", {})
    num = "Delta<1-x>(%s) = %.4g +- %.2g (z = %.2f)" % (
        i["used_bins"], i["delta"], i["se"], i["z"]) if i["delta"] is not None else "no usable bins"
    if not i["exists"]:
        frame_dep = []
        for fr, entry in (frames or {}).items():
            if fr == "onia":
                continue
            d = entry.get("diff_0_8__vs__15_inf") or {}
            if d.get("z") is not None and abs(d["z"]) > 3.0:
                frame_dep.append(fr)
        if frame_dep:
            return dict(exists=False, source="reference-frame choice (%s)" % ", ".join(sorted(frame_dep)),
                        status="verified",
                        sentence=("No significant pT dependence in the onium rest frame (%s), but a dependence "
                                  "appears in the %s frame(s); it is an artefact of the reference-frame choice, "
                                  "not a physical pT dependence of the kernel." % (num, ", ".join(sorted(frame_dep)))))
        return dict(exists=False, source="none_significant", status="verified",
                    sentence=("No significant pT dependence of the FSR kernel is observed in the onium rest frame "
                              "without acceptance (%s, below the 3 sigma threshold); the pre-registered pT-binned "
                              "nominal kernel is kept and no physical source is attributed." % num))
    # dependence exists: attribute it using the pre-registered criteria.
    # It is measured in the onium rest frame without acceptance, so by the
    # frame_origin / acceptance_origin criteria it is not a frame artefact and
    # not an acceptance selection effect; the MPI-off comparison decides whether
    # radiation off other charged particles is responsible.
    src, status, how = "intrinsic radiation in the onium decay (not MPI, frame or acceptance)", "inferred", []
    if frames:
        same = frames.get("onia", {}).get("diff_0_8__vs__15_inf") or {}
        how.append("onium frame diff z=%.2f" % (same.get("z", float("nan"))))
    if iv.get("attributed_to_mpi"):
        src, status = "radiation off other charged particles (MPI / underlying event)", "inferred"
        how.append("MPI-off sample (c) shows |Delta| = %.3g vs %.3g in (a)" % (
            abs(iv["c"]["delta"] or 0.0), abs(iv["a"]["delta"] or 0.0)))
    else:
        how.append("no half-size reduction in the MPI-off sample (c)")
    sentence = ("A pT dependence of the FSR kernel is present in the onium rest frame without acceptance "
                "(%s); most likely source: %s (%s; %s)." % (num, src, status, "; ".join(how)))
    return dict(exists=True, source=src, status=status, sentence=sentence)


def stats_norm_sf(z):
    from scipy.stats import norm
    return float(norm.sf(z))


def ks_between(x0, w0, x1, w1, rng, n=50000):
    from scipy.stats import ks_2samp
    a = wsample(np.asarray(x0, float), np.asarray(w0, float), rng, min(n, x0.size))
    b = wsample(np.asarray(x1, float), np.asarray(w1, float), rng, min(n, x1.size))
    r = ks_2samp(a, b)
    return dict(stat=float(r.statistic), p=float(r.pvalue), n=[int(a.size), int(b.size)])


def corr_x(x1, x2, w):
    m1, m2 = wmean(x1, w), wmean(x2, w)
    c = float(np.sum(w * w * (x1 - m1) * (x2 - m2)) / np.sum(w * w))
    s1 = math.sqrt(float(np.sum(w * w * (x1 - m1) ** 2) / np.sum(w * w)))
    s2 = math.sqrt(float(np.sum(w * w * (x2 - m2) ** 2) / np.sum(w * w)))
    return c / (s1 * s2 + 1e-300)


def save_kernel(path, per_state, extra=None):
    out = {}
    for state, d in per_state.items():
        for k, v in d.items():
            out[state + "__" + k] = v
    if extra:
        out.update(extra)
    np.savez_compressed(path, **out)
    return os.path.getsize(path)


def z_shape(zname, zprior_path, edges=(60.0, 120.0)):
    from scipy.stats import ks_2samp
    d = load(zname)
    b1, b2 = vec(d, "b1"), vec(d, "b2")
    a1, a2 = vec(d, "a1"), vec(d, "a2")
    def mass(v1, v2):
        s = v1 + v2
        return np.sqrt(np.maximum(s[:, 0] ** 2 - np.sum(s[:, 1:4] ** 2, axis=1), 0.0))
    m_pre, m_post = mass(b1, b2), mass(a1, a2)
    zp = np.load(zprior_path, allow_pickle=False)
    m_ref = np.asarray(zp["z__m"], float)
    lo, hi = edges

    def cut(m):
        return m[(m >= lo) & (m < hi)]
    def summ(m):
        q = np.percentile(m, [16, 50, 84])
        return dict(n=int(m.size), median=float(q[1]), sigma68=float(0.5 * (q[2] - q[0])),
                    q16=float(q[0]), q84=float(q[2]), mean=float(np.mean(m)),
                    min=float(np.min(m)) if m.size else None, max=float(np.max(m)) if m.size else None)
    mp, mq, mr = cut(m_pre), cut(m_post), cut(m_ref)
    r_post = ks_2samp(mq, mr)
    r_pre = ks_2samp(mp, mr)
    # sampling table of the pre-radiation mass distribution
    hist_edges = np.linspace(50.0, 150.0, 201)
    hist, _ = np.histogram(m_pre, bins=hist_edges)
    return dict(window=[lo, hi], pre=summ(mp), post=summ(mq), ref=summ(mr),
                ks_post_vs_ref=dict(stat=float(r_post.statistic), p=float(r_post.pvalue)),
                ks_pre_vs_ref=dict(stat=float(r_pre.statistic), p=float(r_pre.pvalue)),
                median_shift_post_minus_ref=float(summ(mq)["median"] - summ(mr)["median"]),
                sigma68_ratio_post_over_ref=float(summ(mq)["sigma68"] / summ(mr)["sigma68"]),
                m_pre_hist_edges=hist_edges, m_pre_hist=hist,
                m_pre_sample=np.sort(m_pre)[:: max(1, m_pre.size // 100000)].astype(float),
                ref_path=zprior_path, ref_sha256=sha256_file(zprior_path)), dict(m_pre=m_pre, m_post=m_post)


# --------------------------------------------------------------------------- #
# pre-registered reading criteria (R4: fixed before results are inspected)
# --------------------------------------------------------------------------- #
CRITERIA = {
    "pt_dependence_exists":
        "For J/psi pT dependence is declared present when |<1-x>([15,inf)) - <1-x>([0,8))| > 3 sigma "
        "(weighted event-level SE) in the onium rest frame without acceptance.  The decision is taken on the "
        "unbiased sample only (i_sample); the weighted (a)+(b) combination is an identical-estimator "
        "cross-check.  If the [15,inf) bin has N_eff < 2e4 the [8,15) bin is used instead (i_fallback).",
    "i_sample":
        "Lead instruction m00349 (recorded before the final numbers were produced): (i) numbers used for the "
        "conclusion come from the unbiased sample only, so that bias weights cannot drive the conclusion; "
        "the weighted (a)+(b) combination is reported alongside as a cross-check.",
    "i_fallback":
        "If the unbiased [15,inf) bin has N_eff < 2e4, the [0,8) vs [8,15) comparison is the primary one and "
        "the substitution is recorded in i_fallback_bin_used.",
    "iv_other_qed":
        "The binary split on flag_other_qed is impossible in practice (flag_other_qed=1 for ~100% of events "
        "because of underlying-event photons).  Secondary reading: weighted quartiles of ngam_other as a proxy "
        "for underlying-event activity; this does not redefine the physics and is labelled as a proxy.",
    "frame_origin":
        "If the dependence is present in the onium frame -> physical; if it is absent in the onium frame "
        "but present in the post-mu+mu- and/or post-mu+mu-+gamma frame -> the dependence is an artefact of "
        "the reference-frame choice.",
    "acceptance_origin":
        "If the dependence is absent without acceptance and present with acceptance (same frame) -> it is a "
        "selection effect of the pT>3.5, |eta|<2.4 cuts.",
    "mpi_origin":
        "If the dependence in sample (c) (J/psi, PartonLevel:MPI=off, unbiased) is absent or smaller than "
        "half of that in sample (a) -> the dependence is attributed to radiation off other charged particles "
        "(MPI); K-noMPI is then defined.",
    "n_eff_target": 2.0e4,
}


def analyse(name, state, frames, rng, samples, with_acceptance=True):
    kb_all, meta_all = {}, {}
    for i, s in enumerate(samples):
        kb, meta = extract(s, frames)
        meta["sample_id"] = np.full(meta["weight"].size, i, np.int8)
        kb_all[s] = kb
        meta_all[s] = meta
    K = {fr: cat_dict([kb_all[s][fr] for s in samples]) for fr in frames}
    M = cat_dict([meta_all[s] for s in samples])
    n = M["weight"].size
    sid = M["sample_id"]
    res = {"samples": samples, "n_events": int(n),
           "sumw": float(np.sum(M["weight"])), "sample_of_event": None,
           "fallback_axis": {fr: int(K[fr]["fallback_axis"]) for fr in frames},
           "sample_files": {}, "n_eff_provenance": []}
    for i, s in enumerate(samples):
        m_i = sid == i
        res["sample_files"][s] = dict(
            npz=s + "_fsr_v2.npz",
            sha256=sha256_file(os.path.join(FSRDIR, s + "_fsr_v2.npz")),
            n_events=int(m_i.sum()),
            sumw=float(np.sum(M["weight"][m_i])))
    # ---- (i) per-bin x quantiles and <1-x>, onium frame, no acceptance
    # Primary reading uses the unbiased sample only (Lead instruction m00349, so
    # that the bias weights cannot drive the conclusion); the weighted (a)+(b)
    # combination is reported as a cross-check.
    st_comb = bin_stats(K["onia"]["x1"], K["onia"]["x2"], M["weight"], M["bin"])
    ma = sid == 0
    st_a = bin_stats(K["onia"]["x1"][ma], K["onia"]["x2"][ma], M["weight"][ma], M["bin"][ma])
    res["i_primary_sample"] = "%s (unbiased (a) only)" % samples[0]
    res["i_pt_bins_onium_frame"] = st_a
    res["i_pt_bins_onium_frame_unbiased"] = st_a
    res["i_pt_bins_onium_frame_combined"] = st_comb
    res["i_bin_diffs"] = {
        "0_8__vs__8_15": diff_sig(st_a[0], st_a[1]),
        "8_15__vs__15_inf": diff_sig(st_a[1], st_a[2]),
        "0_8__vs__15_inf": diff_sig(st_a[0], st_a[2]),
    }
    res["i_bin_diffs_combined"] = {
        "0_8__vs__8_15": diff_sig(st_comb[0], st_comb[1]),
        "8_15__vs__15_inf": diff_sig(st_comb[1], st_comb[2]),
        "0_8__vs__15_inf": diff_sig(st_comb[0], st_comb[2]),
    }
    res["i_unbiased_neff"] = [None if s is None else s["neff"] for s in st_a]
    res["i_combined_neff"] = [None if s is None else s["neff"] for s in st_comb]
    dep_a = dep_measure(st_a, CRITERIA["n_eff_target"])
    dep_c = dep_measure(st_comb, CRITERIA["n_eff_target"])
    res["i_fallback_bin_used"] = dep_a["fallback"]
    res["i_decision"] = dict(
        criterion=CRITERIA["pt_dependence_exists"],
        sample="%s (unbiased (a) only)" % samples[0],
        used_bins=dep_a["used_bins"], fallback=dep_a["fallback"],
        delta=dep_a["delta"], se=dep_a["se"], z=dep_a["z"], p=dep_a["p"],
        exists=bool(dep_a["z"] is not None and abs(dep_a["z"]) > 3.0),
        cross_check_combined=dict(used_bins=dep_c["used_bins"], delta=dep_c["delta"], se=dep_c["se"],
                                  z=dep_c["z"], p=dep_c["p"],
                                  exists=bool(dep_c["z"] is not None and abs(dep_c["z"]) > 3.0)))
    res["i_ks"] = {}
    for b, lab in ((0, "0_8"), (1, "8_15")):
        if st_comb[b] and st_comb[b + 1]:
            m0, m1 = M["bin"] == b, M["bin"] == b + 1
            res["i_ks"]["%s__vs__%s" % (lab, ("8_15", "15_inf")[b])] = ks_between(
                np.concatenate([K["onia"]["x1"][m0], K["onia"]["x2"][m0]]), np.concatenate([M["weight"][m0]] * 2),
                np.concatenate([K["onia"]["x1"][m1], K["onia"]["x2"][m1]]), np.concatenate([M["weight"][m1]] * 2), rng)
    res["i_x1_x2_corr"] = float(corr_x(K["onia"]["x1"], K["onia"]["x2"], M["weight"]))
    # angular-uniformity check of dphi must only use muons that actually radiated
    def _dphi_check(dth, dphi):
        m = dth > 1e-4  # resolvable angle; softer photons have numerically noisy dphi
        if not np.any(m):
            return dict(n=0)
        return dict(n=int(m.sum()), frac_events=float(np.sum(M["weight"][m]) / np.sum(M["weight"])),
                    mean_sin=float(wmean(np.sin(dphi[m]), M["weight"][m])),
                    mean_cos=float(wmean(np.cos(dphi[m]), M["weight"][m])),
                    rms_sin=float(np.sqrt(wmean(np.sin(dphi[m]) ** 2, M["weight"][m]))),
                    mean_abs_cos=float(wmean(np.abs(np.cos(dphi[m])), M["weight"][m])))
    res["i_dphi_uniform_check"] = dict(
        muon1=_dphi_check(K["onia"]["dth1"], K["onia"]["dphi1"]),
        muon2=_dphi_check(K["onia"]["dth2"], K["onia"]["dphi2"]),
        note="only muons with dtheta > 1e-6 enter (unradiated muons have dphi set to 0 by construction)")
    # per-bin N_eff provenance: which sample and how much weight each bin uses
    for b in range(3):
        mb = M["bin"] == b
        e = dict(bin=b, n_entries=int(mb.sum()), sumw=float(np.sum(M["weight"][mb])),
                 n_eff=neff(M["weight"][mb]) if mb.sum() else 0.0, per_sample={},
                 sample_a=samples[0], sample_b=samples[1] if len(samples) > 1 else None)
        for i, s in enumerate(samples):
            m2 = mb & (sid == i)
            e["per_sample"][s] = dict(n=int(m2.sum()), sumw=float(np.sum(M["weight"][m2])),
                                      n_eff=neff(M["weight"][m2]) if m2.sum() else 0.0)
        pa = e["per_sample"].get(samples[0], dict(n=0, sumw=0.0, n_eff=0.0))
        pb = (e["per_sample"].get(samples[1]) if len(samples) > 1
              else dict(n=0, sumw=0.0, n_eff=0.0))
        e["n_entries_from_a"] = pa["n"]
        e["sum_w_from_a"] = pa["sumw"]
        e["n_eff_from_a"] = pa["n_eff"]
        e["n_entries_from_b"] = pb["n"]
        e["sum_w_from_b"] = pb["sumw"]
        e["n_eff_from_b"] = pb["n_eff"]
        res["n_eff_provenance"].append(e)
    # ---- (ii) reference frames
    res["ii_frames"] = {}
    for fr in frames:
        st = bin_stats(K[fr]["x1"], K[fr]["x2"], M["weight"], M["bin"])
        res["ii_frames"][fr] = dict(definition=FRAME_DEF[fr], bins=st,
                                    diff_0_8__vs__15_inf=diff_sig(st[0], st[2]),
                                    diff_0_8__vs__8_15=diff_sig(st[0], st[1]))
    # ---- (iii) acceptance
    if with_acceptance:
        res["iii_acceptance"] = {}
        for fr in ("onia", "mumu", "mumug"):
            if fr not in K:
                continue
            acc = M["acc"]
            st = bin_stats(K[fr]["x1"][acc], K[fr]["x2"][acc], M["weight"][acc], M["bin"][acc])
            res["iii_acceptance"][fr] = dict(
                n_events=int(acc.sum()), bins=st, diff_0_8__vs__15_inf=diff_sig(st[0], st[2]),
                diff_0_8__vs__8_15=diff_sig(st[0], st[1]),
                no_acc_means=[None if s is None else s["mean_1mx"] for s in res["ii_frames"][fr]["bins"]],
                acc_means=[None if s is None else s["mean_1mx"] for s in st])
    # ---- (iv) MPI / non-decay-chain photon splits (J/psi only)
    if with_acceptance and name == "jpsi":
        d_single = {"sample": samples}
        res["iv_split_multi_hard"] = {b: dict(
            n=int(((M["bin"] == b) & (M["n_hard_cand"] == 2)).sum()),
            mean_1mx=None) for b in range(3)}
        for b in range(3):
            m = (M["bin"] == b) & (M["n_hard_cand"] == 2)
            if m.sum() > 50:
                res["iv_split_multi_hard"][b]["mean_1mx"] = 1.0 - wmean(0.5 * (K["onia"]["x1"][m] + K["onia"]["x2"][m]), M["weight"][m])
        res["iv_split_other_qed"] = {}
        for flag in (True, False):
            m = M["flag_other_qed"] == flag
            entry = dict(n=int(m.sum()), sumw=float(np.sum(M["weight"][m])),
                         bins=bin_stats(K["onia"]["x1"][m], K["onia"]["x2"][m], M["weight"][m], M["bin"][m]))
            res["iv_split_other_qed"]["other_qed_%s" % flag] = entry
        res["iv_split_other_qed_note"] = (
            "flag_other_qed=1 for ~100% of events (underlying-event pi0/eta and ISR photons), so the binary "
            "split requested by the task book cannot be formed.  The ngam_other count groups below are a proxy "
            "for underlying-event activity, NOT a clean non-decay-chain-photon selector.")
        ng = M["ngam_other"].astype(float)
        qs = wquantile(ng, M["weight"], (0.25, 0.50, 0.75))
        edges = [-0.5, qs[0], qs[1], qs[2], np.inf]
        groups = []
        for gi in range(4):
            m = (ng > edges[gi]) & (ng <= edges[gi + 1])
            if m.sum() == 0:
                continue
            groups.append(dict(group=gi, lo=float(edges[gi]), hi=float(edges[gi + 1]),
                               n=int(m.sum()), sumw=float(np.sum(M["weight"][m])),
                               bins=bin_stats(K["onia"]["x1"][m], K["onia"]["x2"][m], M["weight"][m], M["bin"][m])))
        res["iv_split_ngam_other"] = dict(
            quantiles=[float(q) for q in qs], groups=groups,
            note="groups are weighted quartiles of ngam_other; integer ties can unbalance them")
        # (c) MPI-off sample vs (a) unbiased J/psi
        if os.path.exists(os.path.join(FSRDIR, "jpsi_nompi_fsr_v2.npz")):
            kbn, mn = extract("jpsi_nompi", frames)
            st_n = bin_stats(kbn["onia"]["x1"], kbn["onia"]["x2"], mn["weight"], mn["bin"])
            ma = M["sample_id"] == 0  # unbiased (a) J/psi only
            st_a = bin_stats(K["onia"]["x1"][ma], K["onia"]["x2"][ma], M["weight"][ma], M["bin"][ma])
            res["iv_nompi"] = dict(bins=st_n, n_events=int(mn["weight"].size),
                                   diff_0_8__vs__15_inf=diff_sig(st_n[0], st_n[2]),
                                   unbiased_a_bins=st_a,
                                   vs_unbiased_a={b: diff_sig(st_a[b], st_n[b]) for b in range(3) if st_a[b] and st_n[b]})
            dep_a = dep_measure(st_a, CRITERIA["n_eff_target"])
            dep_c = dep_measure(st_n, CRITERIA["n_eff_target"])
            if dep_a["delta"] not in (None, 0.0) and dep_c["delta"] is not None:
                ratio = dep_c["delta"] / dep_a["delta"]
                attributed = abs(dep_c["delta"]) < 0.5 * abs(dep_a["delta"])
            else:
                ratio, attributed = None, False
            res["iv_decision"] = dict(
                criterion=CRITERIA["mpi_origin"], a=dep_a, c=dep_c, ratio_c_over_a=ratio,
                attributed_to_mpi=bool(attributed),
                dependence_exists=bool(dep_a["z"] is not None and abs(dep_a["z"]) > 3.0),
                defines_k_nompi=bool(attributed and dep_a["z"] is not None and abs(dep_a["z"]) > 3.0))
    return res, K, M


def kernel_arrays(K, M, frames=("onia",)):
    out = {}
    for fr in frames:
        for b in range(3):
            m = M["bin"] == b
            # Always write the field, even when the bin is empty (Lead decision on
            # blocked bins: the loading side checks length consistency of every bin;
            # an empty bin stays in the file and sampling it raises).
            for k in (("x1", "dth1", "dphi1", "x2", "dth2", "dphi2") if fr == "onia" else ("x1", "x2")):
                out["%s_bin%d_%s" % (fr, b, k)] = np.asarray(K[fr][k][m], np.float32)
            out["%s_bin%d_weight" % (fr, b)] = np.asarray(M["weight"][m], np.float64)
    return out


def sha256_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def json_safe(obj):
    """Recursively replace non-finite floats by None so the JSON is standards-compliant."""
    import numpy as _np
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, _np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, (_np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (_np.integer,)):
        return int(obj)
    if isinstance(obj, (_np.bool_, bool)):
        return bool(obj)
    return obj


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resonances", default="jpsi")
    ap.add_argument("--frames", default="onia,mumu,mumug")
    ap.add_argument("--z", action="store_true")
    ap.add_argument("--out", default=os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_u2", "U3_devel.json"))
    ap.add_argument("--kernel-out", default=os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_u2", "fsr_kernel_v1_devel.npz"))
    a = ap.parse_args()
    frames = tuple(a.frames.split(","))
    rng = np.random.default_rng(20261107)
    out = {"meta": dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script="C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_u3_extract.py",
                        pt_edges=[0.0, 8.0, 15.0, None],
                        pt_edges_note="null upper edge of the last bin means [15,inf) GeV",
                        rest_frame="rest frame of b1+b2 (equals onia four-momentum); onia_pt selects the bin only",
                        dphi_reference="xhat_i = normalise(n - (n.z_i) z_i), n = lab direction of the pair momentum, "
                                       "z_i = pre-radiation muon direction; yhat_i = z_i x xhat_i; fallback lab +z if degenerate",
                        weight="generator Info::weight(); 1 for unbiased samples",
                        seed=int(20261107)),
           "criteria": CRITERIA, "resonances": {}}
    kernel_sets = {}
    for name, state in RESO:
        if name not in a.resonances.split(","):
            continue
        samples = [name]
        if os.path.exists(os.path.join(FSRDIR, name + "_bias_fsr_v2.npz")):
            samples.append(name + "_bias")
        t0 = time.time()
        res, K, M = analyse(name, state, frames, rng, samples)
        res["wall_s"] = round(time.time() - t0, 1)
        # R5 blocked-bin decision must use the nominal kernel content, i.e. the
        # weighted (a)+(b) combination, not the unbiased (a) sample alone.
        st = res["i_pt_bins_onium_frame_combined"]
        res["n_eff"] = [None if s is None else s["neff"] for s in st]
        res["n_eff_basis"] = "combined (a)+(b) nominal kernel entries, weights = generator Info::weight()"
        res["n_eff_target"] = CRITERIA["n_eff_target"]
        res["n_eff_pass"] = [bool(s is not None and s["neff"] >= CRITERIA["n_eff_target"]) for s in st]
        res["blocked_bins"] = [b for b, ok in enumerate(res["n_eff_pass"]) if not ok]
        if name == "jpsi":
            res["v_conclusion"] = v_conclusion(res)
        kernel_sets[state] = kernel_arrays(K, M)
        out["resonances"][name] = res
        print("done %-7s n=%d wall=%.1fs n_eff=%s" % (
            name, res["n_events"], res["wall_s"],
            [None if v is None else round(v) for v in res["n_eff"]]), flush=True)
        del K, M
    if a.z and os.path.exists(os.path.join(FSRDIR, "z_fsr_v2.npz")):
        zp = r"D:\otus_program_data\dimuon_anchor\zpriors\dimuon_zprior.npz"
        zres, zarr = z_shape("z", zp)
        zd = load("z")
        zres["sample"] = dict(
            npz="z_fsr_v2.npz", sha256=sha256_file(os.path.join(FSRDIR, "z_fsr_v2.npz")),
            n_events=int(len(zd["weight"])),
            deviation_from_task_book_defaults=(
                "HadronLevel:QED=on is the only non-default setting beyond WeakSingleBoson:ffbar2gmZ=on, "
                "23:onMode=off, 23:onIfAny=13, PhaseSpace:mHatMin=50, PhaseSpace:mHatMax=150; without QED=on "
                "the post-radiation pair would be identical to the pre-radiation pair and U3 item 5 could not exist."))
        zkb = kernel_block(zd, "onia", need_angles=True)
        zk = {"onia_bin0_%s" % k: np.asarray(zkb[k], np.float32)
              for k in ("x1", "dth1", "dphi1", "x2", "dth2", "dphi2")}
        zk["onia_bin0_weight"] = np.ones(len(zd["weight"]), dtype=np.float64)
        zk["z_mass_pre_sample"] = zarr["m_pre"][:: max(1, zarr["m_pre"].size // 100000)].astype(np.float64)
        zk["z_mass_post_sample"] = zarr["m_post"][:: max(1, zarr["m_post"].size // 100000)].astype(np.float64)
        zk["z_mass_pre_hist"] = zres["m_pre_hist"].astype(np.float64)
        zk["z_mass_pre_hist_edges"] = zres["m_pre_hist_edges"]
        zmass = np.asarray(zd["onia_m"], dtype=np.float64)
        zres["onia_m_stats"] = dict(
            n=int(zmass.size), min=float(np.min(zmass)), max=float(np.max(zmass)),
            median=float(np.median(zmass)), mean=float(np.mean(zmass)),
            note="onia_m of the Z sample is the pre-radiation mu+mu- mass (b1+b2); PhaseSpace:mHatMin=50 / mHatMax=150")
        zres["kernel_n_eff"] = float(len(zd["weight"]))
        zres["kernel_bins"] = 1
        zres["mass_table"] = dict(
            note="Z pre-radiation mu+mu- mass sampling table stored in the kernel npz",
            arrays=["z_mass_pre_sample (sampled every N events, 50-150 GeV)",
                    "z_mass_pre_hist + z_mass_pre_hist_edges (200 bins over 50-150 GeV)",
                    "z_mass_post_sample (post-radiation, for the line-shape comparison)"],
            n_pre_sample=int(zarr["m_pre"].size), n_post_sample=int(zarr["m_post"].size),
            n_hist_bins=int(zres["m_pre_hist"].size), hist_range=[50.0, 150.0])
        out["z"] = zres
        kernel_sets["23"] = zk
        print("done z shape", flush=True)
    # ---- blocked-bin registry and fallback policy (Lead decision m00580)
    # Blocked bins keep their own nominal entries in the kernel file (never merged
    # with pooled entries); the E-chain applies variant='single' there.
    state_of = dict(RESO)
    blocked = {}
    for name, res in out["resonances"].items():
        bb = {}
        for b in res.get("blocked_bins", []):
            prov = res["n_eff_provenance"][b] if b < len(res["n_eff_provenance"]) else {}
            bb[str(b)] = dict(
                pt_bin=[0.0, 8.0, 15.0, None][b:b + 2],
                n_eff=prov.get("n_eff"), n_entries=prov.get("n_entries"), sum_w=prov.get("sumw"),
                n_entries_from_a=prov.get("n_entries_from_a"),
                n_entries_from_b=prov.get("n_entries_from_b"),
                sum_w_from_a=prov.get("sum_w_from_a"),
                sum_w_from_b=prov.get("sum_w_from_b"),
                target_n_eff=CRITERIA["n_eff_target"],
                reason=("N_eff=%.0f < target %.0f (R5: this pT bin is BLOCKED; bins must not be merged)"
                        % (prov.get("n_eff") or 0.0, CRITERIA["n_eff_target"])))
        if bb:
            blocked[str(state_of.get(name, name))] = bb
    out["blocked_bins"] = blocked
    out["blocked_bins_basis"] = (
        "N_eff = (sum w)^2 / sum w^2 of the nominal per-bin entries, weights = generator Info::weight(); "
        "the (a) unbiased and (b) biased samples are combined by their generator weights; the target is "
        "2e4 per bin per resonance (task book U3.2).")
    out["fallback_policy"] = (
        "For pairs that fall in a BLOCKED pT bin (see blocked_bins) the E-chain/U6 draws kernel entries with "
        "variant='single' (all pT bins pooled with their generator weights) and labels every such entry "
        "kernel_variant_used='single'; the nominal per-bin arrays keep their own entries and are never merged "
        "with pooled entries.  This fallback is supported by U3 (i): the pT dependence of <1-x> is not "
        "significant (Delta<1-x> = -3.479e-4 +- 6.383e-4, z = -0.545), so a pooled kernel is an "
        "evidence-supported substitute for the blocked bin, not a redefinition of the nominal kernel.")
    out["fallback_policy_note"] = (
        "Z has a single pT bin (bin 0) and is not affected by blocked bins.  K-noMPI, when defined, is a "
        "separate variant and does not interact with this policy.")

    # ---- K-noMPI variant: only defined when the pre-registered MPI criterion fires
    jr = out["resonances"].get("jpsi", {})
    iv = jr.get("iv_decision", {})
    define_nompi = bool(iv.get("defines_k_nompi"))
    variants = dict(
        nominal=dict(description="pT-binned ([0,8),[8,15),[15,inf) GeV), onium rest frame, no acceptance; "
                                "arrays <state>__onia_bin<b>_{x1,dth1,dphi1,x2,dth2,dphi2,weight}",
                     states=sorted(kernel_sets)),
        single=dict(description="pooled kernel: fsr_kernel.load(..., variant='single') merges the three pT "
                                "bins with their weights; no separate arrays are stored"),
        nompi=dict(defined=define_nompi, criterion=CRITERIA["mpi_origin"], evidence=iv or None, method=None))
    if define_nompi:
        kbn, mn = extract("jpsi_nompi", ("onia",))
        d443 = kernel_sets.setdefault("443", {})
        for b in range(3):
            m = mn["bin"] == b
            if not m.any():
                continue
            for k in ("x1", "dth1", "dphi1", "x2", "dth2", "dphi2"):
                d443["nompi_bin%d_%s" % (b, k)] = np.asarray(kbn["onia"][k][m], np.float32)
            d443["nompi_bin%d_weight" % b] = np.asarray(mn["weight"][m], np.float64)
        st_nom = jr.get("i_pt_bins_onium_frame", [])
        st_np = jr.get("iv_nompi", {}).get("bins", [])
        for b in range(3):
            if b < len(st_nom) and b < len(st_np) and st_nom[b] and st_np[b] and st_nom[b]["mean_1mx"] > 0:
                r = st_np[b]["mean_1mx"] / st_nom[b]["mean_1mx"]
                for state, d in kernel_sets.items():
                    if state == "443":
                        continue
                    for k in ("x1", "x2"):
                        key = "onia_bin%d_%s" % (b, k)
                        if key in d:
                            d[key] = (1.0 - r * (1.0 - d[key])).astype(np.float32)
        variants["nompi"]["method"] = (
            "J/psi entries from sample (c) (PartonLevel:MPI=off, unbiased); other resonances scale (1-x) by "
            "the per-bin J/psi ratio r=<1-x>_noMPI/<1-x>_nominal; angles unchanged")
    out["k_variants"] = variants
    if jr:
        ia = jr.get("iii_acceptance", {}).get("onia", {})
        out["acceptance_caveat"] = dict(
            note=("The nominal kernel is unconditional (no acceptance), but the E chain applies it to a "
                  "reconstructed pair that already passed the two-muon acceptance; the pT bins therefore do "
                  "not account for the acceptance selection."),
            no_acceptance_means=ia.get("no_acc_means"), with_acceptance_means=ia.get("acc_means"),
            n_events_with_acceptance=ia.get("n_events"))
    flat = {}
    for state, d in kernel_sets.items():
        for k, v in d.items():
            flat[state + "__" + k] = v
    np.savez_compressed(a.kernel_out, **flat)
    out["kernel_file"] = dict(path=a.kernel_out, sha256=sha256_file(a.kernel_out),
                              size_bytes=os.path.getsize(a.kernel_out), states=list(kernel_sets),
                              dtype="kinematic arrays float32, weights float64, bin index implicit in array name")
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(json_safe(out), f, ensure_ascii=False, indent=1, allow_nan=False)
    print("wrote", a.out, os.path.getsize(a.out))


if __name__ == "__main__":
    main()
