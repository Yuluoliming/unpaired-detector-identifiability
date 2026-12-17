# -*- coding: utf-8 -*-
"""Shared definitions for T3 (record 12353 verification).

Conventions fixed by the task book (R4) and used by every t3_*.py script:

* D4 grid: |eta| edges 0, 0.6, 1.2, 1.8, 2.4 and pT edges 3.5, 5, 8, 15, 40, 200 GeV;
  cell index = eta_bin * 5 + pt_bin, using **gen-level** pT and |eta|.
* Residuals: r_k = pT_gen/pT_reco - 1 (primary), r_pt = pT_reco/pT_gen - 1,
  dEta = eta_reco - eta_gen, dPhi = phi_reco - phi_gen folded to (-pi, pi].
* Robust statistics: med, sigma68 = (q84-q16)/2, sigma_IQR = IQR/1.349,
  f3 / f5 = fraction with |r - med| > 3*sigma68 / > 5*sigma68, and N.
* Bootstrap: 100 resamples over events, seed 20261105.  Groups with more than
  1e6 events may be bootstrapped on a random 1e6-event subsample (recorded in output).
"""
import json
import os

import awkward as ak
import numpy as np
import uproot

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1
NCELL = N_ETA * N_PT          # 20
OUTSIDE = NCELL               # bucket index for muons outside the grid
SEED = 20261105
MC = r"D:\cms_opendata\12353\DYJetsToLL.root"
DATA_DIMUON = r"D:\otus_program_data\dimuon_anchor\data\Run2012BC_DoubleMuParked_Muons.root"
DATA_DIELEC = r"D:\otus_program_data\dimuon_anchor\data\Run2012B_DoubleElectron.root"
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIFY = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify")


def cell_of(pt, eta):
    """Grid cell index (eta_bin*5+pt_bin) from gen-level pT/eta; -1 if outside."""
    aeta = np.abs(eta)
    ie = np.searchsorted(ETA_EDGES, aeta, side="right") - 1
    ip = np.searchsorted(PT_EDGES, pt, side="right") - 1
    ok = (ie >= 0) & (ie < N_ETA) & (ip >= 0) & (ip < N_PT)
    return np.where(ok, ie * N_PT + ip, -1)


def cell_labels():
    lab = []
    for i in range(N_ETA):
        for j in range(N_PT):
            lab.append(f"eta[{ETA_EDGES[i]},{ETA_EDGES[i + 1]})_pt[{PT_EDGES[j]},{PT_EDGES[j + 1]})")
    lab.append("outside")
    return lab


def residuals(rpt, reta, rphi, gpt, geta, gphi):
    r_k = gpt / rpt - 1.0
    r_pt = rpt / gpt - 1.0
    deta = reta - geta
    dphi = (rphi - gphi + np.pi) % (2.0 * np.pi) - np.pi
    return r_k, r_pt, deta, dphi


def stats(v):
    """Robust statistics of one sample (finite values only)."""
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return {"N": 0, "med": None, "sigma68": None, "sigma_IQR": None, "f3": None, "f5": None}
    q16, q50, q84 = np.percentile(v, [16.0, 50.0, 84.0])
    s68 = 0.5 * (q84 - q16)
    q25, q75 = np.percentile(v, [25.0, 75.0])
    siqr = (q75 - q25) / 1.349
    if s68 > 0:
        f3 = float(np.mean(np.abs(v - q50) > 3.0 * s68))
        f5 = float(np.mean(np.abs(v - q50) > 5.0 * s68))
    else:
        f3 = f5 = 0.0
    return {"N": int(v.size), "med": float(q50), "sigma68": float(s68),
            "sigma_IQR": float(siqr), "f3": f3, "f5": f5}


def boot_stats(v, ev, nboot=100, seed=SEED, max_events=1_000_000):
    """Bootstrap over events. Returns per-statistic standard deviation and the
    number of events actually resampled.

    v, ev: 1-D arrays of equal length (ev = event index, int).
    """
    v = np.asarray(v, dtype=np.float64)
    ev = np.asarray(ev, dtype=np.int64)
    out = {"nboot": int(nboot), "note": ""}
    if v.size < 10:
        out.update({"n_events_used": 0, "std": {}})
        return out
    uniq_ev = np.unique(ev)
    if uniq_ev.size > max_events:
        rng0 = np.random.default_rng(seed)
        keep_ev = rng0.choice(uniq_ev, size=max_events, replace=False)
        keep_ev.sort()
        mask = np.isin(ev, keep_ev)
        v = v[mask]
        ev = ev[mask]
        out["note"] = f"event subsample {max_events} of {uniq_ev.size}"
        uniq_ev = keep_ev
    eidx = np.searchsorted(uniq_ev, ev)
    order = np.argsort(v, kind="stable")
    vs = v[order]
    eidx_s = eidx[order]
    nev = uniq_ev.size
    rng = np.random.default_rng(seed)

    stats_arr = {k: [] for k in ("med", "sigma68", "sigma_IQR", "f3", "f5")}
    for _ in range(nboot):
        draw = rng.integers(0, nev, size=nev)
        w_event = np.bincount(draw, minlength=nev).astype(np.float64)
        wt = w_event[eidx_s]
        cw = np.cumsum(wt)
        tot = cw[-1]
        if tot <= 0:
            continue

        def wq(q):
            target = q * tot
            k = int(np.searchsorted(cw, target))
            k = min(k, len(vs) - 1)
            return float(vs[k])

        med = wq(0.5)
        q16, q84 = wq(0.16), wq(0.84)
        s68 = 0.5 * (q84 - q16)
        q25, q75 = wq(0.25), wq(0.75)
        siqr = (q75 - q25) / 1.349
        if s68 > 0:
            f3 = float(np.sum(wt[np.abs(vs - med) > 3.0 * s68]) / tot)
            f5 = float(np.sum(wt[np.abs(vs - med) > 5.0 * s68]) / tot)
        else:
            f3 = f5 = 0.0
        stats_arr["med"].append(med)
        stats_arr["sigma68"].append(s68)
        stats_arr["sigma_IQR"].append(siqr)
        stats_arr["f3"].append(f3)
        stats_arr["f5"].append(f5)

    out["n_events_used"] = int(nev)
    out["n_values_used"] = int(v.size)
    out["std"] = {k: float(np.std(a, ddof=1)) if len(a) > 1 else None for k, a in stats_arr.items()}
    out["mean"] = {k: float(np.mean(a)) if a else None for k, a in stats_arr.items()}
    return out


def iter_mc(branches, step=1_000_000, entry_stop=None):
    """Iterate over the 12353 MC Events tree.

    Note (verified 2026-11-06): uproot 5.7.6's top-level uproot.iterate()
    silently ignores ``entry_stop``, so a "partial" read would silently read
    the whole file.  TTree.iterate() honours it, so use that here.
    """
    fh = uproot.open(MC)
    try:
        tree = fh["Events"]
        yield from tree.iterate(list(branches), step_size=step, library="ak",
                                entry_stop=entry_stop)
    finally:
        fh.close()


def dump(obj, name):
    os.makedirs(VERIFY, exist_ok=True)
    path = os.path.join(VERIFY, name)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    return path
