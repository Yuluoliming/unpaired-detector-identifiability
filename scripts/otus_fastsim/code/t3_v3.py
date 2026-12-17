# -*- coding: utf-8 -*-
"""T3 V3: charge, phi and signed-eta structure of the r_k response.

Task book section V3 (docs/OTUS_FASTSIM_T3_DATA_VERIFICATION_FOR_DEEPSEEK_2026-11-05.md,
lines 110-120).  Reference sample: record 12353 DYJetsToLL.root, Events tree.

Conventions (fixed by t3_common / R4):
  * only gen-matched muons with |GenPart_pdgId| == 13 are used;
  * D4 grid from **gen** pT and |eta|; cell = eta_bin*5 + pt_bin; bucket 20 = outside;
  * r_k = pT_gen/pT_reco - 1;
  * robust stats med / sigma68 / sigma_IQR / f3 / f5 / N;
  * bootstrap over events, 100 resamples, seed 20261105.

Charge is taken from the reconstructed muon (Muon_charge), because r_k is a
reconstructed-object residual.  V1 measured a 3.4% reco/gen charge
inconsistency among |pdgId|=13 matches; that is stated as a caveat, not corrected.

The task book asks only for a description of the structure; no model
(delta k/k = A - eps*k + q*M/k) is fitted here.

Output: verify/V3_charge_phi.json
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

OUT = os.path.join(C.VERIFY, "V3_charge_phi.json")

BRANCHES = [
    "nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_genPartIdx",
    "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId",
]

NBUCKET = C.NCELL + 1
PHI_EDGES = np.linspace(-np.pi, np.pi, 13)          # 12 bins
PT_COLUMNS = [("pt_15-40", 3), ("pt_5-8", 1)]       # (name, pt_bin index)
SETA_EDGES = np.array([-2.4, -1.8, -1.2, -0.6, 0.0, 0.6, 1.2, 1.8, 2.4])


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


def paired_med_diff(v1, e1, v2, e2, nboot=100, seed=C.SEED, max_events=1_000_000):
    """Paired event-level bootstrap of med(v1) - med(v2).

    The same event-weight vector is applied to both samples, so the error
    includes the correlation from the shared event sample.
    """
    out = {"nboot": int(nboot), "seed": int(seed), "note": "",
           "n_values_1": int(v1.size), "n_values_2": int(v2.size)}
    if v1.size < 10 or v2.size < 10:
        out["std"] = None
        return out
    uev = np.unique(np.concatenate([e1, e2]))
    if uev.size > max_events:
        rng0 = np.random.default_rng(seed)
        keep = np.sort(rng0.choice(uev, size=max_events, replace=False))
        m1 = np.isin(e1, keep)
        m2 = np.isin(e2, keep)
        v1, e1 = v1[m1], e1[m1]
        v2, e2 = v2[m2], e2[m2]
        out["note"] = "event subsample %d of %d" % (max_events, int(uev.size))
        uev = keep
    i1 = np.searchsorted(uev, e1)
    i2 = np.searchsorted(uev, e2)
    o1 = np.argsort(v1, kind="stable")
    o2 = np.argsort(v2, kind="stable")
    vs1, i1s = v1[o1], i1[o1]
    vs2, i2s = v2[o2], i2[o2]
    nev = int(uev.size)
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(nboot):
        w = np.bincount(rng.integers(0, nev, size=nev), minlength=nev).astype(np.float64)
        s1 = _wstats(vs1, w[i1s])
        s2 = _wstats(vs2, w[i2s])
        if s1 is None or s2 is None:
            continue
        diffs.append(s1[0] - s2[0])
    out["n_replicates_ok"] = len(diffs)
    out["n_events_used"] = nev
    if len(diffs) > 1:
        out["std"] = float(np.std(diffs, ddof=1))
        out["mean"] = float(np.mean(diffs))
    else:
        out["std"] = None
    return out


def _stats_block(v, ev, nboot=100, with_boot=True):
    st = C.stats(v)
    if with_boot and v.size >= 10:
        bt = C.boot_stats(v, ev, nboot=nboot)
        st["boot_std"] = bt["std"]
        st["boot_events_used"] = bt.get("n_events_used")
        if bt.get("note"):
            st["boot_note"] = bt["note"]
    return st


def main(limit=None, step=1_000_000, nboot=100):
    t_start = time.time()
    bufs = {k: [] for k in ("rk", "ev", "cell", "charge", "geta", "gphi")}
    n_events = 0
    n_abs13 = 0
    n_abs13_outside = 0
    n_plus = 0
    n_minus = 0

    for ch in uproot.iterate(C.MC + ":Events", expressions=BRANCHES, step_size=step,
                             library="ak"):
        nev = int(len(ch["nMuon"]))
        ev_base = n_events
        ev_id = np.arange(ev_base, ev_base + nev, dtype=np.int64)
        n_events += nev
        mu_cnt = np.asarray(ak.to_numpy(ch["nMuon"]), dtype=np.int64)
        gp_cnt = np.asarray(ak.to_numpy(ch["nGenPart"]), dtype=np.int64)
        gp_off = np.concatenate([[0], np.cumsum(gp_cnt)])
        flat_ev = np.repeat(ev_id, mu_cnt)
        idx = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_genPartIdx"])), dtype=np.int64)
        n_gp_per_mu = np.repeat(gp_cnt, mu_cnt)
        ok = (idx >= 0) & (idx < n_gp_per_mu)
        idx_safe = np.where(ok, idx, 0)
        pos = gp_off[flat_ev - ev_base] + idx_safe
        gpdg = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_pdgId"])))
        sel = ok & (np.abs(gpdg[pos]) == 13)
        if not sel.any():
            continue
        n_abs13 += int(sel.sum())
        gpt = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_pt"])))[pos][sel].astype(np.float64)
        geta = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_eta"])))[pos][sel].astype(np.float64)
        gphi = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_phi"])))[pos][sel].astype(np.float64)
        rpt = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_pt"])))[sel].astype(np.float64)
        reta = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_eta"])))[sel].astype(np.float64)
        rphi = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_phi"])))[sel].astype(np.float64)
        rq = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_charge"])))[sel]
        ev_sel = flat_ev[sel]

        cell = C.cell_of(gpt, geta)
        bucket = np.where(cell < 0, C.NCELL, cell).astype(np.int8)
        n_abs13_outside += int((cell < 0).sum())
        n_plus += int((rq > 0).sum())
        n_minus += int((rq < 0).sum())

        r_k, _r_pt, _deta, _dphi = C.residuals(rpt, reta, rphi, gpt, geta, gphi)
        bufs["rk"].append(r_k)
        bufs["ev"].append(ev_sel)
        bufs["cell"].append(bucket)
        bufs["charge"].append(rq.astype(np.int8))
        bufs["geta"].append(geta)
        bufs["gphi"].append(gphi)

        if n_events % 5_000_000 < nev:
            print("  ... %d events, %d abs13 muons, %.1fs"
                  % (n_events, n_abs13, time.time() - t_start), flush=True)
        if limit is not None and n_events >= limit:
            break

    rk = np.concatenate(bufs["rk"])
    ev = np.concatenate(bufs["ev"])
    cellb = np.concatenate(bufs["cell"])
    chg = np.concatenate(bufs["charge"])
    geta = np.concatenate(bufs["geta"])
    gphi = np.concatenate(bufs["gphi"])
    print("  loaded %d values; building outputs ..." % rk.size, flush=True)

    labels = C.cell_labels()
    # ---------------- (1) per cell, per charge ----------------
    cells = []
    for b in range(NBUCKET):
        entry = {"cell": b if b < C.NCELL else "outside", "label": labels[b]}
        sub = {}
        for cname, cval in (("plus", 1), ("minus", -1)):
            m = (cellb == b) & (chg == cval)
            sub[cname] = {"N": int(m.sum()),
                          "r_k": _stats_block(rk[m], ev[m], nboot)}
        mP = (cellb == b) & (chg == 1)
        mM = (cellb == b) & (chg == -1)
        diff = None
        if sub["plus"]["N"] > 0 and sub["minus"]["N"] > 0:
            diff = float(sub["plus"]["r_k"]["med"] - sub["minus"]["r_k"]["med"])
        pb = paired_med_diff(rk[mP], ev[mP], rk[mM], ev[mM], nboot=nboot)
        entry.update({
            "N_plus": int(mP.sum()), "N_minus": int(mM.sum()),
            "plus": sub["plus"], "minus": sub["minus"],
            "med_diff_plus_minus": diff,
            "med_diff_err_paired": pb.get("std"),
            "med_diff_err_independent": (
                float(np.hypot(sub["plus"]["r_k"]["boot_std"]["med"],
                               sub["minus"]["r_k"]["boot_std"]["med"]))
                if sub["plus"]["N"] > 10 and sub["minus"]["N"] > 10 else None),
            "bootstrap": {"method": "paired over events",
                          "n_events_used": pb.get("n_events_used"),
                          "n_replicates_ok": pb.get("n_replicates_ok"),
                          "note": pb.get("note", "")},
        })
        cells.append(entry)

    # ---------------- (2) phi structure ----------------
    # key = ((eta_bin*2 + ptcol)*12 + phi_bin)*2 + charge_idx
    ie = np.searchsorted(C.ETA_EDGES, np.abs(geta), side="right") - 1
    phi_bin = np.searchsorted(PHI_EDGES, gphi, side="right") - 1
    phi_bin = np.clip(phi_bin, 0, 11)
    eta_ok = (ie >= 0) & (ie < C.N_ETA)
    ptc = cellb % 5
    phi_rows = []
    for colname, pti in PT_COLUMNS:
        in_col = eta_ok & (ptc == pti)
        for bi in range(C.N_ETA):
            row = {"eta_bin": bi,
                   "eta_abs_range": [float(C.ETA_EDGES[bi]), float(C.ETA_EDGES[bi + 1])],
                   "pt_column": colname,
                   "pt_range": [float(C.PT_EDGES[pti]), float(C.PT_EDGES[pti + 1])],
                   "phi_edges": [float(x) for x in PHI_EDGES],
                   "plus": {"N": [], "med": [], "med_err": []},
                   "minus": {"N": [], "med": [], "med_err": []}}
            base = in_col & (ie == bi)
            for cname, cval in (("plus", 1), ("minus", -1)):
                basec = base & (chg == cval)
                for k in range(12):
                    m = basec & (phi_bin == k)
                    v = rk[m]
                    st = _stats_block(v, ev[m], nboot, with_boot=True)
                    row[cname]["N"].append(int(st["N"]))
                    row[cname]["med"].append(st["med"])
                    row[cname]["med_err"].append(
                        st["boot_std"]["med"] if st.get("boot_std") else None)
            for cname in ("plus", "minus"):
                meds = [x for x in row[cname]["med"] if x is not None]
                errs = [x for x in row[cname]["med_err"] if x is not None]
                row[cname]["med_max_minus_min"] = (float(max(meds) - min(meds))
                                                   if len(meds) > 1 else None)
                row[cname]["median_med_err"] = (float(np.median(errs)) if errs else None)
            phi_rows.append(row)
            print("  phi row eta=%d %s done %.1fs" % (bi, colname, time.time() - t_start),
                  flush=True)

    # ---------------- (3) signed eta bins ----------------
    se_bin = np.searchsorted(SETA_EDGES, geta, side="right") - 1
    se_ok = (se_bin >= 0) & (se_bin < len(SETA_EDGES) - 1)
    seta_rows = []
    for bi in range(len(SETA_EDGES) - 1):
        row = {"eta_bin": bi,
               "eta_range": [float(SETA_EDGES[bi]), float(SETA_EDGES[bi + 1])],
               "plus": {}, "minus": {}}
        for cname, cval in (("plus", 1), ("minus", -1)):
            m = se_ok & (se_bin == bi) & (chg == cval)
            st = _stats_block(rk[m], ev[m], nboot, with_boot=True)
            row[cname] = {"N": int(st["N"]), "med": st["med"], "med_err":
                          st["boot_std"]["med"] if st.get("boot_std") else None,
                          "sigma68": st["sigma68"],
                          "sigma68_err": st["boot_std"]["sigma68"]
                          if st.get("boot_std") else None}
        if row["plus"]["N"] > 0 and row["minus"]["N"] > 0:
            row["med_diff_plus_minus"] = float(row["plus"]["med"] - row["minus"]["med"])
        seta_rows.append(row)

    out = {
        "meta": {
            "task": "T3 V3 - charge / phi / signed-eta structure of r_k",
            "task_book": ("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/OTUS_FASTSIM_T3_DATA_VERIFICATION_FOR_DEEPSEEK_2026-11-05.md"
                          " section V3 (lines 110-120)"),
            "file": C.MC,
            "tree": "Events",
            "events_read": int(n_events),
            "partial": bool(limit is not None and n_events < 30458871),
            "elapsed_seconds": round(time.time() - t_start, 1),
            "chunk_size": int(step),
            "grid": {"eta_edges": C.ETA_EDGES.tolist(), "pt_edges": C.PT_EDGES.tolist(),
                     "cell_index": "eta_bin*5+pt_bin from gen pT and gen |eta|; 20 = outside"},
            "cell_labels": labels,
            "bootstrap": {"nboot": int(nboot), "seed": int(C.SEED),
                          "resampling": "events, multinomial weights",
                          "event_cap": 1_000_000},
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t3_v3.py",
        },
        "selection": {
            "mc_file": C.MC,
            "tree": "Events",
            "branches_muon": ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi",
                              "Muon_charge", "Muon_genPartIdx"],
            "branches_gen": ["nGenPart", "GenPart_pt", "GenPart_eta",
                             "GenPart_phi", "GenPart_pdgId"],
            "gen_match": "Muon_genPartIdx >= 0 and Muon_genPartIdx < nGenPart",
            "pdgid_cut": "abs(GenPart_pdgId) == 13",
            "charge": "Muon_charge (+1 = mu+, -1 = mu-); reco charge is used because r_k "
                      "is a reconstructed-object residual",
            "charge_caveat": "V1 measured 3.4% reco/gen charge inconsistency among "
                             "|pdgId|=13 matches; not corrected here",
            "residual": "r_k = pT_gen/pT_reco - 1",
            "phi_source": "GenPart_phi (gen-level; reco phi differs by O(1e-4))",
            "eta_source": "GenPart_eta (gen-level), signed for the signed-eta table, "
                          "|eta| for the grid",
        },
        "counts": {"n_muons_abs13": int(n_abs13),
                   "n_muons_abs13_outside_grid": int(n_abs13_outside),
                   "n_plus": int(n_plus), "n_minus": int(n_minus)},
        "cells": cells,
        "phi_structure": {
            "definition": {
                "eta_bins": "D4 |eta| edges 0,0.6,1.2,1.8,2.4 (gen)",
                "pt_columns": {name: [float(C.PT_EDGES[pti]), float(C.PT_EDGES[pti + 1])]
                               for name, pti in PT_COLUMNS},
                "phi_edges": [float(x) for x in PHI_EDGES],
                "phi_bins": 12,
                "content": "per bin: N, med(r_k), bootstrap std of med",
            },
            "rows": phi_rows,
        },
        "signed_eta": {
            "definition": {"eta_edges": [float(x) for x in SETA_EDGES],
                           "comment": "gen eta, all pT (no pT cut), charge split"},
            "rows": seta_rows,
        },
        "notes": [
            "Descriptive only; the model delta k/k = A - eps*k + q*M/k was NOT fitted.",
            "med_diff_err_paired is the std of a paired event-level bootstrap of "
            "med(mu+) - med(mu-); med_diff_err_independent is the quadrature sum of the "
            "two separate bootstrap errors and is given for comparison.",
            "Cells where a charge has N < 100 are reported but their difference errors "
            "should be read with the printed N.",
        ],
    }
    os.makedirs(C.VERIFY, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("counts", out["counts"])
    print("elapsed %.1f s; wrote %s" % (time.time() - t_start, OUT))


if __name__ == "__main__":
    lim = None
    if len(sys.argv) > 1 and sys.argv[1] != "full":
        lim = int(sys.argv[1])
    main(limit=lim)
