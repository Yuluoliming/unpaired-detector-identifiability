# -*- coding: utf-8 -*-
"""T3 V2: low-pT muon origin proxies (A/B/C) and response differences.

Task book section V2 (docs/OTUS_FASTSIM_T3_DATA_VERIFICATION_FOR_DEEPSEEK_2026-11-05.md,
lines 94-108).  Reference sample: record 12353 DYJetsToLL.root, Events tree.

Conventions (fixed by t3_common / R4):
  * only gen-matched muons with |GenPart_pdgId| == 13 are used;
  * D4 grid from **gen** pT and |eta|: cell = eta_bin*5 + pt_bin, -1 -> bucket 20 (outside);
  * r_k = pT_gen/pT_reco - 1, dEta = eta_reco - eta_gen,
    dPhi = phi_reco - phi_gen folded to (-pi, pi];
  * robust stats med / sigma68 / sigma_IQR / f3 / f5 / N;
  * bootstrap over events, 100 resamples, seed 20261105 (t3_common.boot_stats).

Output: verify/V2_origin_proxies.json

Extra (requested by the Lead, not in the task book): the same per-cell r_k
statistics with the additional requirement dR(reco, gen) < 0.1, key `clean_dr01`,
for groups A/B/C only (med / sigma68 / N).  The main tables do NOT apply this cut.
"""
import json
import os
import sys
import time

import awkward as ak
import numpy as np
import uproot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t3_common as C  # noqa: E402

OUT = os.path.join(C.VERIFY, "V2_origin_proxies.json")

BRANCHES = [
    "nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_genPartIdx",
    "Muon_pfRelIso04_all", "Muon_dxy", "Muon_dz", "Muon_softId", "Muon_tightId",
    "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId",
]

GROUP_NAMES = ["A", "B", "C"]
NGROUP_ALL = 4                    # A, B, C, none
NBUCKET = C.NCELL + 1             # 20 cells + outside

GROUP_DEF_TEXT = {
    "A": "pfRelIso04_all < 0.15 且 |dxy| < 0.02 cm 且 |dz| < 0.1 cm",
    "B": "pfRelIso04_all > 0.3 且 |dxy| < 0.02 cm",
    "C": "|dxy| > 0.05 cm",
    "none": "不属于 A/B/C 的任何 μ（单列计数）",
}
GROUP_DEF_MACHINE = {
    "A": {"Muon_pfRelIso04_all": "< 0.15", "abs(Muon_dxy)_cm": "< 0.02",
          "abs(Muon_dz)_cm": "< 0.1"},
    "B": {"Muon_pfRelIso04_all": "> 0.3", "abs(Muon_dxy)_cm": "< 0.02"},
    "C": {"abs(Muon_dxy)_cm": "> 0.05"},
}


def classify(iso, dxy, dz):
    """Return group index (0=A, 1=B, 2=C, 3=none) and the three boolean masks.

    The three definitions are mutually exclusive by construction (A requires
    iso<0.15, B requires iso>0.3; A/B require |dxy|<0.02 while C requires
    |dxy|>0.05).  The pairwise overlap counts are still measured and reported.
    """
    adxy = np.abs(dxy)
    adz = np.abs(dz)
    a = (iso < 0.15) & (adxy < 0.02) & (adz < 0.1)
    b = (iso > 0.3) & (adxy < 0.02)
    c = adxy > 0.05
    g = np.full(iso.size, 3, dtype=np.int8)
    g[c] = 2
    g[b] = 1
    g[a] = 0
    return g, a, b, c


def _wstats(vs, wt):
    """Weighted med / sigma68 / f3 for pre-sorted values vs and weights wt."""
    cw = np.cumsum(wt)
    tot = cw[-1]
    if tot <= 0:
        return None
    n1 = vs.size - 1

    def wq(q):
        k = int(np.searchsorted(cw, q * tot))
        return float(vs[k if k <= n1 else n1])

    med = wq(0.5)
    s68 = 0.5 * (wq(0.84) - wq(0.16))
    if s68 > 0:
        f3 = float(np.sum(wt[np.abs(vs - med) > 3.0 * s68]) / tot)
    else:
        f3 = 0.0
    return med, s68, f3


def paired_boot(va, eva, vb, evb, nboot=100, seed=C.SEED, max_events=1_000_000):
    """Paired event-level bootstrap for the B-vs-A (or C-vs-A) comparison.

    The same event-weight vector is applied to both groups, so the reported
    bootstrap errors of the ratio/difference include the correlation induced by
    the shared event sample.  Values are resampled by event weights computed
    from one multinomial draw per replicate (same scheme as t3_common.boot_stats).
    """
    out = {"nboot": int(nboot), "seed": int(seed), "note": "",
           "n_values_a": int(va.size), "n_values_b": int(vb.size)}
    if va.size < 100 or vb.size < 10:
        out["std"] = None
        out["mean"] = None
        return out
    uev = np.unique(np.concatenate([eva, evb]))
    if uev.size > max_events:
        rng0 = np.random.default_rng(seed)
        keep = np.sort(rng0.choice(uev, size=max_events, replace=False))
        ma = np.isin(eva, keep)
        mb = np.isin(evb, keep)
        va, eva = va[ma], eva[ma]
        vb, evb = vb[mb], evb[mb]
        out["note"] = "event subsample %d of %d" % (max_events, int(uev.size))
        uev = keep
    ia = np.searchsorted(uev, eva)
    ib = np.searchsorted(uev, evb)
    oa = np.argsort(va, kind="stable")
    ob = np.argsort(vb, kind="stable")
    vsa, ias = va[oa], ia[oa]
    vsb, ibs = vb[ob], ib[ob]
    nev = int(uev.size)
    rng = np.random.default_rng(seed)
    ratio, df3, dmed = [], [], []
    for _ in range(nboot):
        w = np.bincount(rng.integers(0, nev, size=nev), minlength=nev).astype(np.float64)
        sa = _wstats(vsa, w[ias])
        sb = _wstats(vsb, w[ibs])
        if sa is None or sb is None or sa[1] <= 0:
            continue
        ratio.append(sb[1] / sa[1])
        df3.append(sb[2] - sa[2])
        dmed.append(sb[0] - sa[0])
    out["n_replicates_ok"] = len(ratio)
    out["n_events_used"] = nev
    if len(ratio) > 1:
        out["std"] = {"sigma68_ratio": float(np.std(ratio, ddof=1)),
                      "f3_diff": float(np.std(df3, ddof=1)),
                      "med_diff": float(np.std(dmed, ddof=1))}
        out["mean"] = {"sigma68_ratio": float(np.mean(ratio)),
                       "f3_diff": float(np.mean(df3)),
                       "med_diff": float(np.mean(dmed))}
    else:
        out["std"] = None
        out["mean"] = None
    return out


def _stats_block(v, ev, nboot=100):
    st = C.stats(v)
    if v.size >= 10:
        bt = C.boot_stats(v, ev, nboot=nboot)
        st["boot_std"] = bt["std"]
        st["boot_events_used"] = bt.get("n_events_used")
        if bt.get("note"):
            st["boot_note"] = bt["note"]
    else:
        st["boot_std"] = None
    return st


def main(limit=None, step=1_000_000, nboot=100):
    t_start = time.time()
    acc = {(b, g): {"rk": [], "deta": [], "dphi": [], "ev": [], "soft": [], "tight": [], "dr": []}
           for b in range(NBUCKET) for g in range(3)}
    cnt_all = np.zeros(NBUCKET * NGROUP_ALL, dtype=np.int64)   # bucket*4 + group
    cnt_in_bucket = np.zeros(NBUCKET, dtype=np.int64)
    overlap = {"A_and_B": 0, "A_and_C": 0, "B_and_C": 0}
    n_events = 0
    n_mu_reco = 0
    n_mu_matched = 0
    n_abs13 = 0
    n_abs13_outside = 0

    for ch in uproot.iterate(C.MC + ":Events", expressions=BRANCHES, step_size=step,
                             library="ak"):
        nev = int(len(ch["nMuon"]))
        ev_base = n_events
        ev_id = np.arange(ev_base, ev_base + nev, dtype=np.int64)
        n_events += nev
        mu_cnt = np.asarray(ak.to_numpy(ch["nMuon"]), dtype=np.int64)
        gp_cnt = np.asarray(ak.to_numpy(ch["nGenPart"]), dtype=np.int64)
        n_mu_reco += int(mu_cnt.sum())
        gp_off = np.concatenate([[0], np.cumsum(gp_cnt)])
        flat_ev = np.repeat(ev_id, mu_cnt)
        idx = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_genPartIdx"])), dtype=np.int64)
        n_gp_per_mu = np.repeat(gp_cnt, mu_cnt)
        ok = (idx >= 0) & (idx < n_gp_per_mu)
        n_mu_matched += int(ok.sum())
        idx_safe = np.where(ok, idx, 0)
        pos = gp_off[flat_ev - ev_base] + idx_safe

        gpt_all = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_pt"])))
        geta_all = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_eta"])))
        gphi_all = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_phi"])))
        gpdg_all = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_pdgId"])))

        sel = ok & (np.abs(gpdg_all[pos]) == 13)
        if not sel.any():
            continue
        n_abs13 += int(sel.sum())

        gpt = gpt_all[pos][sel].astype(np.float64)
        geta = geta_all[pos][sel].astype(np.float64)
        gphi = gphi_all[pos][sel].astype(np.float64)
        rpt = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_pt"])))[sel].astype(np.float64)
        reta = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_eta"])))[sel].astype(np.float64)
        rphi = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_phi"])))[sel].astype(np.float64)
        iso = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_pfRelIso04_all"])))[sel].astype(np.float64)
        dxy = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_dxy"])))[sel].astype(np.float64)
        dz = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_dz"])))[sel].astype(np.float64)
        soft = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_softId"])))[sel]
        tight = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_tightId"])))[sel]
        ev_sel = flat_ev[sel]

        cell = C.cell_of(gpt, geta)
        bucket = np.where(cell < 0, C.NCELL, cell).astype(np.int16)
        n_abs13_outside += int((cell < 0).sum())

        gidx, a, b, c = classify(iso, dxy, dz)
        overlap["A_and_B"] += int((a & b).sum())
        overlap["A_and_C"] += int((a & c).sum())
        overlap["B_and_C"] += int((b & c).sum())

        key = bucket.astype(np.int64) * NGROUP_ALL + gidx
        cnt_all += np.bincount(key, minlength=NBUCKET * NGROUP_ALL)
        cnt_in_bucket += np.bincount(bucket, minlength=NBUCKET)

        r_k, _r_pt, deta, dphi = C.residuals(rpt, reta, rphi, gpt, geta, gphi)
        dr = np.sqrt(deta * deta + dphi * dphi)

        selg = gidx < 3
        if selg.any():
            kb = bucket[selg].astype(np.int64) * 4 + gidx[selg]
            uk = np.unique(kb)
            for k in uk:
                m = kb == k
                bkt = int(k) >> 2
                gi = int(k) & 3
                d = acc[(bkt, gi)]
                d["rk"].append(r_k[selg][m])
                d["deta"].append(deta[selg][m])
                d["dphi"].append(dphi[selg][m])
                d["ev"].append(ev_sel[selg][m])
                d["soft"].append(soft[selg][m])
                d["tight"].append(tight[selg][m])
                d["dr"].append(dr[selg][m].astype(np.float32))

        if n_events % 5_000_000 < nev:
            print("  ... %d events, %d abs13 muons, %.1fs"
                  % (n_events, n_abs13, time.time() - t_start), flush=True)
        if limit is not None and n_events >= limit:
            break

    labels = C.cell_labels()
    cells = []
    summary = []
    clean = []
    for b in range(NBUCKET):
        entry = {"cell": b if b < C.NCELL else "outside",
                 "label": labels[b],
                 "n_abs13": int(cnt_in_bucket[b]),
                 "counts": {g: int(cnt_all[b * NGROUP_ALL + i])
                            for i, g in enumerate(GROUP_NAMES + ["none"])},
                 "groups": {}}
        for gi, gname in enumerate(GROUP_NAMES):
            d = acc[(b, gi)]
            rk = np.concatenate(d["rk"]) if d["rk"] else np.empty(0, dtype=np.float64)
            de = np.concatenate(d["deta"]) if d["deta"] else np.empty(0, dtype=np.float64)
            dp = np.concatenate(d["dphi"]) if d["dphi"] else np.empty(0, dtype=np.float64)
            ev = np.concatenate(d["ev"]) if d["ev"] else np.empty(0, dtype=np.int64)
            so = np.concatenate(d["soft"]) if d["soft"] else np.empty(0, dtype=bool)
            ti = np.concatenate(d["tight"]) if d["tight"] else np.empty(0, dtype=bool)
            dr = np.concatenate(d["dr"]) if d["dr"] else np.empty(0, dtype=np.float32)
            g = {"N": int(rk.size),
                 "r_k": _stats_block(rk, ev, nboot),
                 "deta": _stats_block(de, ev, nboot),
                 "dphi": _stats_block(dp, ev, nboot),
                 "softId_rate": float(so.mean()) if so.size else None,
                 "tightId_rate": float(ti.mean()) if ti.size else None}
            m = dr < 0.1
            stc = C.stats(rk[m])
            g["clean_dr01"] = {"N": stc["N"], "med": stc["med"],
                               "sigma68": stc["sigma68"],
                               "fraction_of_group": float(m.mean()) if m.size else None}
            entry["groups"][gname] = g
        cells.append(entry)

        # ---- summary table: B/A and C/A per cell ----
        row = {"cell": entry["cell"], "label": labels[b],
               "n_A": int(cnt_all[b * NGROUP_ALL + 0]),
               "n_B": int(cnt_all[b * NGROUP_ALL + 1]),
               "n_C": int(cnt_all[b * NGROUP_ALL + 2])}
        rkA = np.concatenate(acc[(b, 0)]["rk"]) if acc[(b, 0)]["rk"] else np.empty(0)
        evA = np.concatenate(acc[(b, 0)]["ev"]) if acc[(b, 0)]["ev"] else np.empty(0, dtype=np.int64)
        for gi, pair in ((1, "B"), (2, "C")):
            key = pair + "_over_A"
            if rkA.size < 100:
                row[key] = {"valid": False,
                            "reason": "A group has N < 100 in this cell (N_A=%d)" % rkA.size}
                continue
            rkB = np.concatenate(acc[(b, gi)]["rk"]) if acc[(b, gi)]["rk"] else np.empty(0)
            evB = np.concatenate(acc[(b, gi)]["ev"]) if acc[(b, gi)]["ev"] else np.empty(0, dtype=np.int64)
            if rkB.size == 0:
                row[key] = {"valid": False, "reason": "%s group is empty in this cell" % pair}
                continue
            sA = C.stats(rkA)
            sB = C.stats(rkB)
            if not sA["sigma68"] or not sB["sigma68"] or sA["sigma68"] <= 0:
                row[key] = {"valid": False, "reason": "sigma68(A) == 0"}
                continue
            # va must be group A and vb group B so that the bootstrap statistic
            # sigma68(vb)/sigma68(va) is exactly the reported sB/sA ratio.
            bt = paired_boot(rkA, evA, rkB, evB, nboot=nboot)
            row[key] = {"valid": True,
                        "N_A": int(rkA.size), "N_B": int(rkB.size),
                        "sigma68_ratio": float(sB["sigma68"] / sA["sigma68"]),
                        "sigma68_ratio_err": (bt["std"]["sigma68_ratio"]
                                              if bt.get("std") else None),
                        "f3_diff": float(sB["f3"] - sA["f3"]),
                        "f3_diff_err": (bt["std"]["f3_diff"] if bt.get("std") else None),
                        "med_diff": float(sB["med"] - sA["med"]),
                        "med_diff_err": (bt["std"]["med_diff"] if bt.get("std") else None),
                        "med_A": float(sA["med"]), "med_B": float(sB["med"]),
                        "sigma68_A": float(sA["sigma68"]), "sigma68_B": float(sB["sigma68"]),
                        "bootstrap": {"n_replicates_ok": bt.get("n_replicates_ok"),
                                      "n_events_used": bt.get("n_events_used"),
                                      "note": bt.get("note", "")}}
        summary.append(row)

    # clean_dr01 table (A/B/C only, no bootstrap)
    clean_rows = []
    for b in range(NBUCKET):
        row = {"cell": cells[b]["cell"], "label": labels[b]}
        for gi, gname in enumerate(GROUP_NAMES):
            row[gname] = cells[b]["groups"][gname]["clean_dr01"]
        clean_rows.append(row)

    out = {
        "meta": {
            "task": "T3 V2 - low-pT muon origin proxies and response differences",
            "task_book": ("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/OTUS_FASTSIM_T3_DATA_VERIFICATION_FOR_DEEPSEEK_2026-11-05.md"
                          " section V2 (lines 94-108)"),
            "file": C.MC,
            "tree": "Events",
            "events_read": int(n_events),
            "partial": bool(limit is not None and n_events < 30458871),
            "elapsed_seconds": round(time.time() - t_start, 1),
            "chunk_size": int(step),
            "grid": {"eta_edges": C.ETA_EDGES.tolist(), "pt_edges": C.PT_EDGES.tolist(),
                     "cell_index": "eta_bin*5+pt_bin from gen pT and gen |eta|; -1/20 = outside"},
            "cell_labels": labels,
            "bootstrap": {"nboot": int(nboot), "seed": int(C.SEED),
                          "resampling": "events, multinomial weights (t3_common.boot_stats)",
                          "event_cap": 1_000_000},
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t3_v2.py",
        },
        "selection": {
            "mc_file": C.MC,
            "tree": "Events",
            "gen_match": "Muon_genPartIdx >= 0 and Muon_genPartIdx < nGenPart",
            "pdgid_cut": "abs(GenPart_pdgId) == 13 (gen-level, matched GenPart entry)",
            "branches_muon": ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge",
                              "Muon_genPartIdx", "Muon_pfRelIso04_all", "Muon_dxy",
                              "Muon_dz", "Muon_softId", "Muon_tightId"],
            "branches_gen": ["nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi",
                             "GenPart_pdgId"],
            "residuals": {"r_k": "pT_gen/pT_reco - 1 (primary)",
                          "deta": "eta_reco - eta_gen",
                          "dphi": "phi_reco - phi_gen folded to (-pi, pi]"},
            "groups": {"A": GROUP_DEF_TEXT["A"], "B": GROUP_DEF_TEXT["B"],
                       "C": GROUP_DEF_TEXT["C"], "none": GROUP_DEF_TEXT["none"]},
            "groups_machine": GROUP_DEF_MACHINE,
            "units": {"Muon_dxy": "cm (NanoAOD convention)", "Muon_dz": "cm"},
        },
        "counts": {
            "n_muons_reco": int(n_mu_reco),
            "n_muons_genmatched": int(n_mu_matched),
            "n_muons_abs13": int(n_abs13),
            "n_muons_abs13_outside_grid": int(n_abs13_outside),
            "groups_overall": {g: int(cnt_all[i::NGROUP_ALL].sum())
                               for i, g in enumerate(GROUP_NAMES + ["none"])},
            "group_fractions_of_abs13": {
                g: (float(cnt_all[i::NGROUP_ALL].sum()) / n_abs13 if n_abs13 else None)
                for i, g in enumerate(GROUP_NAMES + ["none"])},
            "overlap_counts": {k: int(v) for k, v in overlap.items()},
            "overlap_note": ("The three definitions are mutually exclusive by construction; "
                             "measured pairwise overlap counts are all 0."),
        },
        "cells": cells,
        "summary_table": summary,
        "clean_dr01": {
            "definition": ("Same grid and groups, r_k recomputed on the subset with "
                           "dR(reco,gen) < 0.1, where dR = sqrt((eta_reco-eta_gen)^2 + "
                           "dphi_folded^2).  No bootstrap; med/sigma68/N only; "
                           "groups A/B/C only."),
            "dr_cut": 0.1,
            "rows": clean_rows,
        },
    }
    os.makedirs(C.VERIFY, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps({"counts": out["counts"]["groups_overall"],
                      "fractions": out["counts"]["group_fractions_of_abs13"],
                      "overlap": out["counts"]["overlap_counts"]},
                     ensure_ascii=False))
    print("summary valid cells:", sum(1 for r in summary if r.get("B_over_A", {}).get("valid")),
          "B/A ;", sum(1 for r in summary if r.get("C_over_A", {}).get("valid")), "C/A")
    print("elapsed %.1f s; wrote %s" % (time.time() - t_start, OUT))


if __name__ == "__main__":
    lim = None
    if len(sys.argv) > 1 and sys.argv[1] != "full":
        lim = int(sys.argv[1])
    main(limit=lim)
