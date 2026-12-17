#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""T3 / V5: correlation between the two muons of the same event (record 12353).

Task book: docs/OTUS_FASTSIM_T3_DATA_VERIFICATION_FOR_DEEPSEEK_2026-11-05.md,
V5 section (lines 136-148).

Selection (main analysis, called "Z pairs" below):
  1. exactly two reco muons in the event whose matched GenPart has |pdgId| = 13;
  2. the two reco muons have opposite charge;
  3. the two matched gen muons have invariant mass in [60, 120] GeV;
  4. both reco muons satisfy dR(reco, gen) < 0.1.
Condition 4 was added on the Lead's instruction after V1 found that 6.1% of the
|pdgId| = 13 matches have dR > 0.3 (Muon_genPartIdx points at a copy of another
particle).  The event count without condition 4 is reported as a control in the
selection funnel, as is the N with the cut.

Quantities per pair: r_k = pT_gen / pT_reco - 1 (t3_common convention),
Delta eta = eta_reco - eta_gen, Delta phi = folded(phi_reco - phi_gen).

Categories from gen |eta| of the two muons: central = |eta| < 1.2,
forward = |eta| >= 1.2.  Categories are unordered:
(central, central) / (central, forward) / (forward, forward).

Null control: the second muon of every pair is replaced by the second muon of
another event of the same category (event mixing, seed 20261105).  Event
mixing is done by permuting the second-muon arrays within a category, with
fixed points of the permutation removed.

Uncertainties: 100 bootstrap resamples over events, seed 20261105, percentile
[2.5, 97.5] interval.  There is exactly one selected pair per event, so
resampling pairs with replacement is resampling events.
"""
import argparse
import json
import os
import sys
import time
from collections import Counter

import awkward as ak
import numpy as np
import uproot
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import t3_common as C

BRANCHES = [
    "nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge",
    "Muon_genPartIdx",
    "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_mass",
    "GenPart_pdgId",
]

CENTRAL_ABS_ETA = 1.2
DR_MAX = 0.1
MASS_Z = (60.0, 120.0)
MASS_LOW = (12.0, 60.0)
NBOOT = 100
SEED = C.SEED
CAT_NAMES = ("central_central", "central_forward", "forward_forward")

FIELDS = ("cat", "rk1", "rk2", "deta1", "dphi1", "deta2", "dphi2")


def _flat(ch, name, dtype=np.float64):
    """Flat 1-D numpy copy of one jagged branch."""
    return ak.to_numpy(ak.flatten(ch[name])).astype(dtype)


def _wrap(dphi):
    return (dphi + np.pi) % (2.0 * np.pi) - np.pi


def _inv_mass(pt1, eta1, phi1, m1, pt2, eta2, phi2, m2):
    """Invariant mass of two four-vectors given pt, eta, phi, mass."""
    px1, py1, pz1 = pt1 * np.cos(phi1), pt1 * np.sin(phi1), pt1 * np.sinh(eta1)
    px2, py2, pz2 = pt2 * np.cos(phi2), pt2 * np.sin(phi2), pt2 * np.sinh(eta2)
    e1 = np.sqrt(px1 * px1 + py1 * py1 + pz1 * pz1 + m1 * m1)
    e2 = np.sqrt(px2 * px2 + py2 * py2 + pz2 * pz2 + m2 * m2)
    e = e1 + e2
    px, py, pz = px1 + px2, py1 + py2, pz1 + pz2
    m2sq = e * e - px * px - py * py - pz * pz
    return np.sqrt(np.maximum(m2sq, 0.0))


def _empty_pairs():
    return {f: np.empty(0, dtype=np.float32) for f in FIELDS}


def process_chunk(ch):
    """Per-chunk selection.  Returns counts plus the selected pair arrays."""
    nmu = ak.to_numpy(ch["nMuon"]).astype(np.int64)
    nev = int(nmu.size)
    if nev == 0:
        return None
    ngp = ak.to_numpy(ch["nGenPart"]).astype(np.int64)
    mu_ev = np.repeat(np.arange(nev, dtype=np.int64), nmu)
    mu_pt = _flat(ch, "Muon_pt")
    mu_eta = _flat(ch, "Muon_eta")
    mu_phi = _flat(ch, "Muon_phi")
    mu_q = _flat(ch, "Muon_charge", np.int64)
    mu_idx = _flat(ch, "Muon_genPartIdx", np.int64)

    gp_off = np.concatenate(([0], np.cumsum(ngp)))
    ngp_of_mu = ngp[mu_ev]
    valid = (mu_idx >= 0) & (mu_idx < ngp_of_mu)
    gp_pos = gp_off[mu_ev] + np.where(valid, mu_idx, 0)
    gp_pt = _flat(ch, "GenPart_pt")[gp_pos]
    gp_eta = _flat(ch, "GenPart_eta")[gp_pos]
    gp_phi = _flat(ch, "GenPart_phi")[gp_pos]
    gp_mass = _flat(ch, "GenPart_mass")[gp_pos]
    gp_pdg = _flat(ch, "GenPart_pdgId", np.int64)[gp_pos]

    is13 = valid & (np.abs(gp_pdg) == 13)
    cnt = np.bincount(mu_ev[is13], minlength=nev)

    counts = {
        "n_events_total": nev,
        "n_mu_total": int(mu_pt.size),
        "n_mu_gen_matched": int(valid.sum()),
        "n_mu_pdgid13": int(is13.sum()),
        "n_events_exactly_two_pdgid13_muons": int(np.sum(cnt == 2)),
        "ord_n2": 0,
        "ord_abs_eta_first_sum": 0.0,
        "ord_abs_eta_second_sum": 0.0,
        "ord_abs_eta_first_gt_second": 0,
        "ord_pt_first_gt_second": 0,
        "z_n": 0,
        "z_pt_first_gt": 0,
        "z_gen_abs_eta_first_gt": 0,
        "z_reco_abs_eta1_sum": 0.0,
        "z_reco_abs_eta2_sum": 0.0,
        "z_gen_abs_eta1_sum": 0.0,
        "z_gen_abs_eta2_sum": 0.0,
    }

    # Diagnostic only: does the storage order of the muons inside an event
    # correlate with |eta| or with pT?  (nMuon == 2 events, no other cut.)
    starts = np.concatenate(([0], np.cumsum(nmu)))
    m2 = nmu == 2
    if np.any(m2):
        i0 = starts[np.flatnonzero(m2)]
        i1 = i0 + 1
        e_first, e_second = np.abs(mu_eta[i0]), np.abs(mu_eta[i1])
        p_first, p_second = mu_pt[i0], mu_pt[i1]
        counts["ord_n2"] += int(m2.sum())
        counts["ord_abs_eta_first_sum"] += float(e_first.sum())
        counts["ord_abs_eta_second_sum"] += float(e_second.sum())
        counts["ord_abs_eta_first_gt_second"] += int((e_first > e_second).sum())
        counts["ord_pt_first_gt_second"] += int((p_first > p_second).sum())

    pos13 = np.flatnonzero(is13)
    pair = pos13[cnt[mu_ev[pos13]] == 2].reshape(-1, 2)
    if pair.size == 0:
        return {"counts": counts, "main": _empty_pairs(), "low": _empty_pairs()}
    if not np.array_equal(mu_ev[pair[:, 0]], mu_ev[pair[:, 1]]):
        raise RuntimeError("pair construction broke event grouping")

    mu1, mu2 = pair[:, 0], pair[:, 1]
    q1, q2 = mu_q[mu1], mu_q[mu2]
    opp = (q1 * q2) < 0

    gpt1, geta1, gphi1, gm1 = gp_pt[mu1], gp_eta[mu1], gp_phi[mu1], gp_mass[mu1]
    gpt2, geta2, gphi2, gm2 = gp_pt[mu2], gp_eta[mu2], gp_phi[mu2], gp_mass[mu2]
    mass = _inv_mass(gpt1, geta1, gphi1, gm1, gpt2, geta2, gphi2, gm2)

    deta1 = mu_eta[mu1] - geta1
    deta2 = mu_eta[mu2] - geta2
    dphi1 = _wrap(mu_phi[mu1] - gphi1)
    dphi2 = _wrap(mu_phi[mu2] - gphi2)
    dr1 = np.sqrt(deta1 * deta1 + dphi1 * dphi1)
    dr2 = np.sqrt(deta2 * deta2 + dphi2 * dphi2)
    dr_ok = (dr1 < DR_MAX) & (dr2 < DR_MAX)
    rk1 = gpt1 / mu_pt[mu1] - 1.0
    rk2 = gpt2 / mu_pt[mu2] - 1.0
    c1 = np.abs(geta1) < CENTRAL_ABS_ETA
    c2 = np.abs(geta2) < CENTRAL_ABS_ETA
    cat = np.where(c1 & c2, 0, np.where(c1 | c2, 1, 2)).astype(np.int8)

    in_z = (mass >= MASS_Z[0]) & (mass <= MASS_Z[1])
    in_low = (mass >= MASS_LOW[0]) & (mass < MASS_LOW[1])
    sel_z = opp & in_z
    sel_low = opp & in_low
    sel_z_dr = sel_z & dr_ok
    sel_low_dr = sel_low & dr_ok

    counts.update({
        "n_pairs_opposite_charge": int(opp.sum()),
        "n_pairs_gen_mass_60_120": int(sel_z.sum()),
        "n_pairs_gen_mass_60_120_both_dr_lt_0p1": int(sel_z_dr.sum()),
        "n_pairs_gen_mass_60_120_fail_dr_cut": int((sel_z & ~dr_ok).sum()),
        "n_pairs_gen_mass_60_120_same_gen_index": int(
            (sel_z & (gp_pos[mu1] == gp_pos[mu2])).sum()),
        "n_pairs_gen_mass_60_120_gen_abs_eta_gt_2p4": int(
            (sel_z & ((np.abs(geta1) > 2.4) | (np.abs(geta2) > 2.4))).sum()),
        "n_pairs_gen_mass_12_60": int(sel_low.sum()),
        "n_pairs_gen_mass_12_60_both_dr_lt_0p1": int(sel_low_dr.sum()),
    })

    # Diagnostic on the selected Z pairs themselves (same ordering question).
    if np.any(sel_z_dr):
        z_reco_e1 = np.abs(mu_eta[mu1][sel_z_dr])
        z_reco_e2 = np.abs(mu_eta[mu2][sel_z_dr])
        z_gen_e1 = np.abs(geta1[sel_z_dr])
        z_gen_e2 = np.abs(geta2[sel_z_dr])
        counts["z_n"] += int(sel_z_dr.sum())
        counts["z_pt_first_gt"] += int((mu_pt[mu1][sel_z_dr] > mu_pt[mu2][sel_z_dr]).sum())
        counts["z_gen_abs_eta_first_gt"] += int((z_gen_e1 > z_gen_e2).sum())
        counts["z_reco_abs_eta1_sum"] += float(z_reco_e1.sum())
        counts["z_reco_abs_eta2_sum"] += float(z_reco_e2.sum())
        counts["z_gen_abs_eta1_sum"] += float(z_gen_e1.sum())
        counts["z_gen_abs_eta2_sum"] += float(z_gen_e2.sum())

    def pack(mask):
        return {
            "cat": cat[mask].astype(np.int8),
            "rk1": rk1[mask].astype(np.float32),
            "rk2": rk2[mask].astype(np.float32),
            "deta1": deta1[mask].astype(np.float32),
            "dphi1": dphi1[mask].astype(np.float32),
            "deta2": deta2[mask].astype(np.float32),
            "dphi2": dphi2[mask].astype(np.float32),
        }

    return {"counts": counts, "main": pack(sel_z_dr), "low": pack(sel_low_dr)}


def concat_pairs(chunks, dtype=np.float32):
    """Concatenate the per-chunk pair dictionaries."""
    out = {}
    for f in FIELDS:
        out[f] = (np.concatenate([c[f] for c in chunks]).astype(dtype)
                  if chunks else np.empty(0, dtype=dtype))
    return out


def _pearson_cov(x, y):
    n = x.size
    mx, my = x.mean(), y.mean()
    dx, dy = x - mx, y - my
    sxy = float(np.dot(dx, dy))
    sxx = float(np.dot(dx, dx))
    syy = float(np.dot(dy, dy))
    denom = n - 1
    cov = sxy / denom
    if sxx > 0 and syy > 0:
        r = sxy / np.sqrt(sxx * syy)
    else:
        r = None
    return r, cov


def _spearman(x, y):
    if x.size < 3:
        return None
    return float(spearmanr(x, y).statistic)


def _marginal(v):
    s = C.stats(v)
    s["mean"] = float(np.mean(v))
    s["std"] = float(np.std(v, ddof=1)) if v.size > 1 else None
    return s


def _boot_cov_pearson(x, y, nboot, seed=SEED):
    """Bootstrap over pairs (= events): multinomial event weights."""
    n = x.size
    rng = np.random.default_rng(seed)
    xx = x * x
    xy = x * y
    yy = y * y
    covs = np.empty(nboot)
    pears = np.full(nboot, np.nan)
    for b in range(nboot):
        w = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(np.float64)
        sw = float(w.sum())
        sx = float(np.dot(w, x))
        sy = float(np.dot(w, y))
        sxx = float(np.dot(w, xx))
        syy = float(np.dot(w, yy))
        sxy = float(np.dot(w, xy))
        covs[b] = (sxy - sx * sy / sw) / (sw - 1.0)
        vx = sxx - sx * sx / sw
        vy = syy - sy * sy / sw
        if vx > 0 and vy > 0:
            pears[b] = (sxy - sx * sy / sw) / np.sqrt(vx * vy)
    return covs, pears


def block_stats(x, y, nboot=NBOOT):
    """Point estimates, bootstrap intervals and marginal r_k statistics."""
    out = {"N": int(x.size), "pearson": None, "spearman": None, "cov": None,
           "cov_ci95": None, "sigma_c": None, "sigma_c_ci95": None,
           "sigma_c_note": None,
           "bootstrap": {"nboot": int(nboot), "seed": int(SEED),
                         "resample_unit": "event (= selected pair, one pair per event)",
                         "interval": "percentile [2.5, 97.5] 95%"}}
    if x.size < 3:
        out["sigma_c_note"] = "N < 3: statistics not defined"
        return out
    r, cov = _pearson_cov(x, y)
    out["pearson"] = None if r is None else float(r)
    out["cov"] = float(cov)
    out["spearman"] = _spearman(x, y)
    out["sigma_c"] = float(np.sqrt(cov)) if cov > 0 else None
    if cov <= 0:
        out["sigma_c_note"] = "cov <= 0: sigma_c = sqrt(cov) undefined"
    covs, pears = _boot_cov_pearson(x, y, nboot)
    lo, hi = np.percentile(covs, [2.5, 97.5])
    out["cov_ci95"] = [float(lo), float(hi)]
    out["bootstrap"]["n_events_used"] = int(x.size)
    out["bootstrap"]["cov_std"] = float(np.std(covs, ddof=1))
    out["bootstrap"]["cov_le_zero_fraction"] = float(np.mean(covs <= 0.0))
    if np.all(np.isfinite(pears)):
        out["bootstrap"]["pearson_std"] = float(np.std(pears, ddof=1))
    else:
        out["bootstrap"]["pearson_std"] = None
    if cov > 0:
        out["sigma_c_ci95"] = [float(np.sqrt(max(lo, 0.0))), float(np.sqrt(max(hi, 0.0)))]
        if lo <= 0.0:
            out["sigma_c_note"] = ("bootstrap cov 2.5% percentile <= 0; "
                                   "lower sigma_c bound clipped to 0")
    out["r_k_marginals"] = {"mu1": _marginal(x), "mu2": _marginal(y)}
    return out


def mixed_perm(n, rng):
    """Random permutation without fixed points (each pair mixes two events)."""
    perm = rng.permutation(n)
    idx = np.arange(n)
    for i in np.flatnonzero(perm == idx):
        j = int((i + 1) % n)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def residual_corr(x, y, y_mix):
    r, cov = _pearson_cov(x, y)
    rm, covm = _pearson_cov(x, y_mix)
    return {"N": int(x.size), "pearson": None if r is None else float(r),
            "spearman": _spearman(x, y), "cov": float(cov),
            "mixed": {"pearson": None if rm is None else float(rm),
                      "cov": float(covm)}}


def analyze(pairs, nboot=NBOOT, with_mixed=True):
    """Run the per-category analysis on one pair sample."""
    out = {}
    rng_mix = np.random.default_rng(SEED)
    groups = [("all", np.ones(pairs["cat"].size, dtype=bool))]
    for cid, name in enumerate(CAT_NAMES):
        groups.append((name, pairs["cat"] == cid))
    for name, m in groups:
        x = pairs["rk1"][m].astype(np.float64)
        y = pairs["rk2"][m].astype(np.float64)
        blk = block_stats(x, y, nboot)
        if with_mixed and x.size >= 3:
            perm = mixed_perm(x.size, rng_mix)
            y_mix = y[perm]
            mblk = block_stats(x, y_mix, nboot)
            mblk["note"] = ("second muon replaced by the second muon of another "
                            "event in the same category (event mixing, seed 20261105); "
                            "x from the real event")
            blk["mixed"] = mblk
            rk = {}
            for tag, v1, v2 in (("dphi", "dphi1", "dphi2"), ("deta", "deta1", "deta2")):
                xr = pairs[v1][m].astype(np.float64)
                yr = pairs[v2][m].astype(np.float64)
                rk[tag] = residual_corr(xr, yr, yr[perm])
            blk["residual_correlations"] = rk
        out[name] = blk
    return out


def summarize(counts, main, low, cats, low_block, nlow):
    n_main = int(main["cat"].size)
    print("=" * 78)
    print("V5 same-event two-muon correlation -- record 12353")
    print("=" * 78)
    print(f"events read                     : {counts['n_events_total']:,}")
    print(f"reco muons (matched)            : {counts['n_mu_total']:,} "
          f"({counts['n_mu_gen_matched']:,} with genPartIdx in range)")
    print(f"|pdgId|=13 matched muons        : {counts['n_mu_pdgid13']:,}")
    print(f"events with exactly two such mu : {counts['n_events_exactly_two_pdgid13_muons']:,}")
    print(f"opposite charge                 : {counts['n_pairs_opposite_charge']:,}")
    print(f"gen mass in [60,120] (no dR cut): {counts['n_pairs_gen_mass_60_120']:,}")
    print(f"  both dR < 0.1 (main)          : {n_main:,}")
    print(f"  fail dR cut                   : {counts['n_pairs_gen_mass_60_120_fail_dr_cut']:,}")
    print(f"gen mass in [12,60)             : {counts['n_pairs_gen_mass_12_60']:,}"
          f" (both dR < 0.1: {counts['n_pairs_gen_mass_12_60_both_dr_lt_0p1']:,})")
    for name in ("all",) + CAT_NAMES:
        b = cats[name]
        if b["N"] == 0:
            print(f"  {name:16s} N=0")
            continue
        mb = b.get("mixed", {})
        print(f"  {name:16s} N={b['N']:>9,}  pearson={_fmt(b['pearson'])}  "
              f"mixed={_fmt(mb.get('pearson'))}  cov={_fmt(b['cov'])}  "
              f"sigma_c={_fmt(b['sigma_c'])} {b['sigma_c_ci95']}")
    if low_block is None:
        print(f"low mass [12,60): N={nlow:,} < 1e4, stats skipped")
    else:
        print(f"low mass [12,60): N={nlow:,} (full analysis)")
        for name in ("all",) + CAT_NAMES:
            b = low_block[name]
            print(f"  {name:16s} N={b['N']:>9,}  pearson={_fmt(b['pearson'])}  "
                  f"mixed={_fmt(b.get('mixed', {}).get('pearson'))}")


def _fmt(v, nd=6):
    if v is None:
        return "None"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x, nd) for x in v) + "]"
    return f"{v:.{nd}g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", type=int, default=0,
                    help="process only the first N events, print the funnel, write nothing")
    ap.add_argument("--step", type=int, default=1_000_000, help="events per chunk")
    ap.add_argument("--out", default=os.path.join(C.VERIFY, "V5_pair_correlation.json"))
    args = ap.parse_args()

    t0 = time.time()
    counts = Counter()
    main_chunks, low_chunks = [], []
    ev_read = 0
    # NB: the installed uproot.iterate ignores entry_stop (silently reads the
    # whole file), so the probe limit is enforced by breaking out of the loop.
    for ch in C.iter_mc(BRANCHES, step=args.step, entry_stop=None):
        res = process_chunk(ch)
        if res is None:
            break
        for k, v in res["counts"].items():
            counts[k] += v
        ev_read += res["counts"]["n_events_total"]
        if res["main"]["cat"].size:
            main_chunks.append(res["main"])
        if res["low"]["cat"].size:
            low_chunks.append(res["low"])
        if args.probe:  # progress for probing only
            print(f"  {ev_read:,} events, {counts['n_pairs_gen_mass_60_120']:,} "
                  f"Z pairs, {time.time() - t0:.1f} s", flush=True)
            if ev_read >= args.probe:
                break

    main_pairs = concat_pairs(main_chunks)
    low_pairs = concat_pairs(low_chunks)
    n_main = int(main_pairs["cat"].size)
    n_low = int(low_pairs["cat"].size)

    if args.probe:
        print("\nPROBE funnel (no JSON written):")
        for k in sorted(counts):
            print(f"  {k:48s} {counts[k]:>12,}")
        print(f"  elapsed {time.time() - t0:.1f} s for {ev_read:,} events")
        frac = ev_read / C_TOTAL_EVENTS if C_TOTAL_EVENTS else 0.0
        if frac > 0:
            print(f"  extrapolated full file: {counts['n_pairs_gen_mass_60_120'] / frac:,.0f} "
                  f"Z pairs, {n_main / frac:,.0f} with dR cut")
        return

    cats = analyze(main_pairs)
    low_block = None
    if n_low >= 10_000:
        low_block = analyze(low_pairs)

    elapsed = time.time() - t0
    funnel = {
        "n_events_total": int(counts["n_events_total"]),
        "n_mu_total": int(counts["n_mu_total"]),
        "n_mu_gen_matched": int(counts["n_mu_gen_matched"]),
        "n_mu_pdgid13": int(counts["n_mu_pdgid13"]),
        "n_events_exactly_two_pdgid13_muons": int(counts["n_events_exactly_two_pdgid13_muons"]),
        "n_pairs_opposite_charge": int(counts["n_pairs_opposite_charge"]),
        "n_pairs_gen_mass_60_120": int(counts["n_pairs_gen_mass_60_120"]),
        "n_pairs_gen_mass_60_120_both_dr_lt_0p1": int(counts["n_pairs_gen_mass_60_120_both_dr_lt_0p1"]),
        "n_pairs_gen_mass_60_120_fail_dr_cut": int(counts["n_pairs_gen_mass_60_120_fail_dr_cut"]),
        "n_pairs_gen_mass_60_120_same_gen_index": int(counts["n_pairs_gen_mass_60_120_same_gen_index"]),
        "n_pairs_gen_mass_60_120_gen_abs_eta_gt_2p4": int(counts["n_pairs_gen_mass_60_120_gen_abs_eta_gt_2p4"]),
        "n_pairs_gen_mass_12_60": int(counts["n_pairs_gen_mass_12_60"]),
        "n_pairs_gen_mass_12_60_both_dr_lt_0p1": int(counts["n_pairs_gen_mass_12_60_both_dr_lt_0p1"]),
    }

    out = {
        "selection": {
            "input_file": C.MC,
            "tree": "Events",
            "definitions": {
                "gen_match": "Muon_genPartIdx >= 0 and < nGenPart",
                "pdgid13_match": "abs(GenPart_pdgId[Muon_genPartIdx]) == 13",
                "pair": ("events with exactly two reco muons satisfying pdgid13_match; "
                         "mu1 = the one with the lower storage index inside the event, "
                         "mu2 = the other; see selection.muon_ordering for the "
                         "eta-correlated storage order of this file"),
                "opposite_charge": "Muon_charge[mu1] * Muon_charge[mu2] < 0",
                "gen_dimuon_mass": ("invariant mass of the two matched GenPart four-vectors "
                                    "built from (pt, eta, phi, mass)"),
                "mass_window_gev": list(MASS_Z),
                "deltaR": ("sqrt(deta^2 + dphi^2) with dphi folded to (-pi, pi]; "
                           "both muons required dR(reco, gen) < 0.1 in the main analysis"),
                "r_k": "pT_gen / pT_reco - 1, as in code/t3_common.py residuals()",
                "category": ("central = |eta_gen| < 1.2, forward = |eta_gen| >= 1.2; "
                             "unordered: (central,central), (central,forward), (forward,forward)"),
            },
            "deltaR_cut": {
                "value": DR_MAX,
                "applied_to": "both muons, main analysis only",
                "reason": ("V1 found 6.1% of |pdgId|=13 matches have dR(reco,gen) > 0.3 "
                           "(genPartIdx points at a copy of another particle); such pairs "
                           "cannot be used for a pair residual correlation"),
                "observed_failure_fraction_in_mass_window_pairs": (
                    float(counts["n_pairs_gen_mass_60_120_fail_dr_cut"]) /
                    float(counts["n_pairs_gen_mass_60_120"])
                    if counts["n_pairs_gen_mass_60_120"] else None),
                "note": ("the dR failure fraction of 6.1% quoted above is over all "
                         "|pdgId|=13 matches; in the Z-pair sample the failure fraction is "
                         "given by observed_failure_fraction_in_mass_window_pairs"),
            },
            "control_no_deltaR_cut": {
                "definition": ("opposite-charge pair, gen mass in [60,120] GeV, "
                               "no dR(reco,gen) requirement"),
                "n_events": int(counts["n_pairs_gen_mass_60_120"]),
            },
            "muon_ordering": {
                "all_two_muon_events": {
                    "N": int(counts["ord_n2"]),
                    "mean_abs_eta_mu_first": (counts["ord_abs_eta_first_sum"] / counts["ord_n2"]
                                              if counts["ord_n2"] else None),
                    "mean_abs_eta_mu_second": (counts["ord_abs_eta_second_sum"] / counts["ord_n2"]
                                               if counts["ord_n2"] else None),
                    "frac_abs_eta_first_gt_second": (counts["ord_abs_eta_first_gt_second"] / counts["ord_n2"]
                                                     if counts["ord_n2"] else None),
                    "frac_pt_first_gt_second": (counts["ord_pt_first_gt_second"] / counts["ord_n2"]
                                                if counts["ord_n2"] else None),
                },
                "selected_z_pairs": {
                    "N": int(counts["z_n"]),
                    "mean_abs_eta_reco_mu1": (counts["z_reco_abs_eta1_sum"] / counts["z_n"]
                                              if counts["z_n"] else None),
                    "mean_abs_eta_reco_mu2": (counts["z_reco_abs_eta2_sum"] / counts["z_n"]
                                              if counts["z_n"] else None),
                    "mean_abs_eta_gen_mu1": (counts["z_gen_abs_eta1_sum"] / counts["z_n"]
                                             if counts["z_n"] else None),
                    "mean_abs_eta_gen_mu2": (counts["z_gen_abs_eta2_sum"] / counts["z_n"]
                                             if counts["z_n"] else None),
                    "frac_abs_eta_gen_mu1_gt_mu2": (counts["z_gen_abs_eta_first_gt"] / counts["z_n"]
                                                    if counts["z_n"] else None),
                    "frac_pt_reco_mu1_gt_mu2": (counts["z_pt_first_gt"] / counts["z_n"]
                                                if counts["z_n"] else None),
                },
                "comment": ("diagnostic only: the in-event storage order of the reco muons "
                            "correlates with |eta| (the first muon is more forward), so mu1 has "
                            "the larger r_k width (forward muons have worse momentum resolution) "
                            "while pT order is close to unbiased.  Every pair statistic reported "
                            "here (pearson, spearman, cov) is symmetric under mu1<->mu2 exchange, "
                            "so the ordering does not bias it.  The mixed control draws mu1 and "
                            "mu2 from the same two marginals, so its null comparison stays fair."),
            },
            "funnel": funnel,
        },
        "n_events": n_main,
        "n_events_no_dr": int(counts["n_pairs_gen_mass_60_120"]),
        "categories": cats,
        "low_mass": {
            "mass_window_gev": list(MASS_LOW),
            "N": n_low,
            "analysis_done": bool(low_block is not None),
            "note": ("task book V5.5: if N < 1e4 only the event count is reported" if low_block is None
                     else "same selection as the Z analysis with the gen mass window replaced"),
            "categories": low_block,
        },
        "bootstrap": {
            "nboot": NBOOT,
            "seed": SEED,
            "resample_unit": "event (= selected pair, one pair per event)",
            "interval": "percentile [2.5, 97.5] 95%",
        },
        "notes": [
            ("real pair: r_k(mu1) vs r_k(mu2) of the same event; r_k = pT_gen/pT_reco - 1, "
             "following code/t3_common.py residuals().  Categories use |eta_gen| and are "
             "unordered in mu1/mu2 (central_forward contains both orderings)."),
            ("mixed control: within each category the second muon is replaced by the second "
             "muon of a different, randomly chosen event (random permutation without fixed "
             "points, seed 20261105), so x and y are independent by construction while the "
             "real mu1/mu2 marginals are preserved; mixed N equals the real N."),
            ("sigma_c = sqrt(cov) is reported only when the point estimate cov > 0; otherwise "
             "it is null and sigma_c_note explains why.  sigma_c_ci95 comes from the "
             "percentile bootstrap of cov over events (100 resamples)."),
            ("bootstrap resamples events (one selected pair per event), so it covers both "
             "muon resolutions and their correlation."),
            ("with N ~ 4.4e6 in the all category, |pearson| ~ 0.0005 and |spearman| ~ 0.006 "
             "are already several sigma; the values are reported as measured, no physical "
             "interpretation is attached."),
        ],
        "meta": {
            "script": os.path.basename(__file__),
            "generated_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "elapsed_s": round(elapsed, 1),
            "step_size_events": args.step,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "awkward": ak.__version__,
            "uproot": uproot.__version__,
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    summarize(counts, main_pairs, low_pairs, cats, low_block, n_low)
    print(f"\nwrote {args.out} ({elapsed:.1f} s)")


C_TOTAL_EVENTS = 30_458_871

if __name__ == "__main__":
    main()
