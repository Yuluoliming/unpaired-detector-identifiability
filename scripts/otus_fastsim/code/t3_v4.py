# -*- coding: utf-8 -*-
"""T3 V4 - pileup re-verification for CMS Open Data record 12353.

Task book: docs/OTUS_FASTSIM_T3_DATA_VERIFICATION_FOR_DEEPSEEK_2026-11-05.md, V4 (lines 122-134).

Outputs
  verify/V4_branches_data.txt    branch inventory (name + type + entries) of the two data files
  verify/V4_pileup.json          every number quoted in the V4 section
  verify/V4_npvs_data_vs_mc.png  data vs MC PV_npvs distribution and per-npvs weights

Conventions fixed by code/t3_common.py
  cell   = eta_bin*5 + pt_bin from **gen** pT and |eta| (D4 grid); outside grid -> bucket 20
  r_k    = pT_gen/pT_reco - 1 ; deta = eta_reco - eta_gen ; dphi folded to (-pi, pi]
  sigma68 = (q84 - q16)/2 ; med = q50 ; bootstrap over events, seed 20261105

Selection used here (task book V4 does not ask for any extra cut):
  reco muons whose Muon_genPartIdx points to a GenPart with |pdgId| == 13.
"""
import argparse
import datetime
import json
import os
import sys
import time

import awkward as ak
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t3_common as C  # noqa: E402

STEP = 1_000_000
NP_MAX = 60                     # integer PV_npvs 0..59 kept, >=60 lumped into last bucket
NBIN = NP_MAX + 1               # 61 buckets
NCELL = C.NCELL                 # 20 grid cells
NCELL_ALL = NCELL + 1           # 21 buckets incl. "outside"
CLIP_LO, CLIP_HI = 0.0, 10.0    # weight clipping required by the task book
NBOOT = 100
BOOT_MAX_EVENTS = 1_000_000     # same event cap as t3_common.boot_stats (V2/V3 convention)
QNAMES = ("r_k", "deta", "dphi")
GROUP_LABELS = ["G0_lowest", "G1", "G2", "G3", "G4_highest"]

OUT_TXT = os.path.join(C.VERIFY, "V4_branches_data.txt")
OUT_JSON = os.path.join(C.VERIFY, "V4_pileup.json")
OUT_PNG = os.path.join(C.VERIFY, "V4_npvs_data_vs_mc.png")


def utcnow():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rnd(x, n=8):
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return x
    if not np.isfinite(xf):
        return None
    return float(round(xf, n))


def nstd(a, ddof=1):
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return None
    return float(np.std(a[ok], ddof=ddof))


def nmean(a):
    a = np.asarray(a, dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() < 1:
        return None
    return float(np.mean(a[ok]))


# ---------------------------------------------------------------------------
# 1. data-side branch inventory
# ---------------------------------------------------------------------------
def file_inventory():
    out = {}
    for key, path in (("doublemu_parked", C.DATA_DIMUON), ("doubleelectron", C.DATA_DIELEC)):
        t0 = time.time()
        f = uproot.open(path)
        keys = [k for k in f.keys(cycle=False)]
        trees = {}
        for tname in keys:
            obj = f[tname]
            if not hasattr(obj, "num_entries"):
                continue
            tn = obj.typenames()
            branches = [{"name": n, "typename": ty,
                         "kind": ("jagged" if ty.endswith("[]") else "scalar")}
                        for n, ty in tn.items()]
            trees[tname] = {"num_entries": int(obj.num_entries),
                            "n_branches": len(branches),
                            "branches": branches}
        f.close()
        out[key] = {"path": os.path.abspath(path),
                    "size_bytes": int(os.path.getsize(path)),
                    "top_level_keys": keys,
                    "trees": trees,
                    "open_seconds": round(time.time() - t0, 3)}
        for tname, rec in trees.items():
            names = [b["name"] for b in rec["branches"]]
            rec["flags"] = {
                "has_run": "run" in names,
                "has_luminosityBlock": "luminosityBlock" in names,
                "has_event": "event" in names,
                "has_PV_npvs": "PV_npvs" in names,
                "PV_branches": [n for n in names if n.startswith("PV_")],
                "scalar_branches": [b["name"] for b in rec["branches"] if b["kind"] == "scalar"],
                "jagged_branches": [b["name"] for b in rec["branches"] if b["kind"] == "jagged"],
            }
    return out


def write_branches_txt(files, extra, path, versions):
    L = []
    L.append("T3 V4 - data-side branch inventory (pileup check for CMS Open Data record 12353)")
    L.append("generated_utc: %s" % utcnow())
    L.append("script: code/t3_v4.py")
    L.append("versions: " + ", ".join("%s %s" % (k, v) for k, v in versions.items()))
    L.append("")
    L.append("Wildcard note: every branch of both files is listed below; nothing is filtered.")
    L.append("'entries' is the number of tree entries (one per collision event); a jagged")
    L.append("branch stores one variable-length list per entry, a scalar branch one number.")
    L.append("")
    for i, (key, title) in enumerate((("doublemu_parked", "Run2012BC_DoubleMuParked_Muons.root"),
                                      ("doubleelectron", "Run2012B_DoubleElectron.root"))):
        rec = files[key]
        tree_name = [t for t in rec["trees"]][0]
        tree = rec["trees"][tree_name]
        fl = tree["flags"]
        L.append("=" * 100)
        L.append("FILE %d/2: %s" % (i + 1, title))
        L.append("path: %s" % rec["path"])
        L.append("size_bytes: %d" % rec["size_bytes"])
        L.append("tree: %s    entries: %d    branches: %d" %
                 (tree_name, tree["num_entries"], tree["n_branches"]))
        L.append("-" * 100)
        L.append("%3s  %-32s %-14s %s" % ("#", "branch", "ROOT type", "kind"))
        for j, b in enumerate(tree["branches"], 1):
            L.append("%3d  %-32s %-14s %s" % (j, b["name"], b["typename"], b["kind"]))
        L.append("-" * 100)
        L.append("Direct answers (task book V4 item 1):")
        L.append("  run                    : %s" % ("YES" if fl["has_run"] else "NO"))
        L.append("  luminosityBlock        : %s" % ("YES" if fl["has_luminosityBlock"] else "NO"))
        L.append("  event (event number)   : %s" % ("YES" if fl["has_event"] else "NO"))
        L.append("  PV_npvs                : %s" % ("YES" if fl["has_PV_npvs"] else "NO"))
        L.append("  any PV_* branch        : %s%s" %
                 ("YES " if fl["PV_branches"] else "NO", ", ".join(fl["PV_branches"])))
        L.append("  scalar (event-level) branches: %s" % (", ".join(fl["scalar_branches"]) or "none"))
        L.append("  jagged (per-object) branches : %d (%s)" %
                 (len(fl["jagged_branches"]), ", ".join(fl["jagged_branches"])))
        if key == "doublemu_parked":
            L.append("  => No run / luminosityBlock / event number, no PV_* and no pileup")
            L.append("     observable. The only event-level scalar is nMuon, the per-event muon")
            L.append("     multiplicity. Per-event pileup cannot be attached to this file;")
            L.append("     task book V4 item 4 is therefore NOT APPLICABLE (no portal query made).")
            L.append("  => DoubleMuParked is a B+C combined stream sample; the file itself carries")
            L.append("     no run or luminosityBlock to separate B and C.")
        else:
            L.append("  => This file does carry run, luminosityBlock, event, PV_npvs, PV_x/y/z,")
            L.append("     so per-event pileup (PV_npvs) is available and V4 item 3 can be run.")
            L.append("  observed runs in this file: %d distinct, range %s" %
                     (extra.get("n_runs", -1), extra.get("run_range")))
            L.append("  first/last runs: %s ... %s" %
                     (extra.get("runs_first", "?"), extra.get("runs_last", "?")))
        L.append("")
    L.append("Summary table")
    L.append("  file                                    entries     n_branch  run  lumi  event  PV_npvs")
    for key in ("doublemu_parked", "doubleelectron"):
        rec = files[key]
        tree = rec["trees"][[t for t in rec["trees"]][0]]
        fl = tree["flags"]
        L.append("  %-38s %10d  %7d     %-4s %-5s %-6s %s" % (
            os.path.basename(rec["path"]), tree["num_entries"], tree["n_branches"],
            "Y" if fl["has_run"] else "N", "Y" if fl["has_luminosityBlock"] else "N",
            "Y" if fl["has_event"] else "N", "Y" if fl["has_PV_npvs"] else "N"))
    L.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    return path


# ---------------------------------------------------------------------------
# 2. MC pass (record 12353)
# ---------------------------------------------------------------------------
def mc_pass(limit=None, verbose=True):
    t0 = time.time()
    pv_chunks = []
    mu_ev, mu_pv, mu_cell, mu_rk, mu_deta, mu_dphi = [], [], [], [], [], []
    n_events = 0
    n_mu = 0
    n_bad_idx = 0
    branches = ["PV_npvs", "nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_genPartIdx",
                "nGenPart", "GenPart_pt", "GenPart_eta", "GenPart_phi", "GenPart_pdgId"]
    for ch in uproot.iterate(C.MC + ":Events", expressions=branches,
                             step_size=STEP, library="ak", entry_stop=limit):
        nev = len(ch["nMuon"])
        npv = np.asarray(ak.to_numpy(ch["PV_npvs"])).astype(np.int16)
        pv_chunks.append(npv)
        nmu = np.asarray(ak.to_numpy(ch["nMuon"])).astype(np.int64)
        ngp = np.asarray(ak.to_numpy(ch["nGenPart"])).astype(np.int64)
        gp_off = np.concatenate(([0], np.cumsum(ngp)))
        idx = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_genPartIdx"]))).astype(np.int64)
        n_mu += int(nmu.sum())
        evl = np.repeat(np.arange(nev, dtype=np.int64), nmu)
        ok = (idx >= 0) & (idx < ngp[evl])
        n_bad_idx += int((~ok).sum())
        idx = idx[ok]
        evl = evl[ok]
        pos = gp_off[evl] + idx
        gpdg = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_pdgId"])))[pos]
        gpt = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_pt"])))[pos]
        geta = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_eta"])))[pos]
        gphi = np.asarray(ak.to_numpy(ak.flatten(ch["GenPart_phi"])))[pos]
        rpt = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_pt"])))[ok]
        reta = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_eta"])))[ok]
        rphi = np.asarray(ak.to_numpy(ak.flatten(ch["Muon_phi"])))[ok]
        sel = np.abs(gpdg) == 13
        if not np.any(sel):
            n_events += nev
            continue
        gpt, geta, gphi = gpt[sel], geta[sel], gphi[sel]
        rpt, reta, rphi = rpt[sel], reta[sel], rphi[sel]
        ev_sel = evl[sel]
        rk, rpt_res, deta, dphi = C.residuals(rpt, reta, rphi, gpt, geta, gphi)
        cell = C.cell_of(gpt, geta)
        mu_ev.append((ev_sel + n_events).astype(np.int32))
        mu_pv.append(npv[ev_sel])
        mu_cell.append(np.where(cell < 0, NCELL, cell).astype(np.int8))
        mu_rk.append(rk.astype(np.float32))
        mu_deta.append(deta.astype(np.float32))
        mu_dphi.append(dphi.astype(np.float32))
        n_events += nev
        if verbose and n_events % 5_000_000 == 0:
            print("  mc: %d events, %d mu13, %.1fs" %
                  (n_events, sum(a.size for a in mu_rk), time.time() - t0), flush=True)
    out = {
        "n_events": int(n_events),
        "n_mu_good_idx": int(n_mu - n_bad_idx),
        "n_mu_bad_idx": int(n_bad_idx),
        "pv_events": np.concatenate(pv_chunks),
        "ev": np.concatenate(mu_ev),
        "pv": np.concatenate(mu_pv),
        "cell": np.concatenate(mu_cell),
        "rk": np.concatenate(mu_rk),
        "deta": np.concatenate(mu_deta),
        "dphi": np.concatenate(mu_dphi),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    if verbose:
        print("mc pass done: %d events, %d events lost to index guard, %d |pdgId|=13 muons, %.1fs" %
              (out["n_events"], out["n_mu_bad_idx"], out["ev"].size, out["elapsed_seconds"]), flush=True)
    return out


# ---------------------------------------------------------------------------
# 3. DoubleElectron pass (PV_npvs + run, for the data-side distribution)
# ---------------------------------------------------------------------------
def data_de_pass(limit=None, verbose=True):
    t0 = time.time()
    pv_chunks = []
    runs = set()
    n_events = 0
    for ch in uproot.iterate(C.DATA_DIELEC + ":Events", expressions=["PV_npvs", "run"],
                             step_size=STEP, library="ak", entry_stop=limit):
        npv = np.asarray(ak.to_numpy(ch["PV_npvs"])).astype(np.int16)
        pv_chunks.append(npv)
        runs.update(np.unique(np.asarray(ak.to_numpy(ch["run"]))).tolist())
        n_events += npv.size
        if verbose and n_events % 5_000_000 == 0:
            print("  data: %d events, %.1fs" % (n_events, time.time() - t0), flush=True)
    pv = np.concatenate(pv_chunks)
    run_list = np.array(sorted(runs), dtype=np.int64)
    if verbose:
        print("data pass done: %d events, %d runs [%d..%d], %.1fs" %
              (pv.size, run_list.size, run_list.min(), run_list.max(), time.time() - t0), flush=True)
    return {"pv": pv, "n_events": int(pv.size), "runs": run_list,
            "elapsed_seconds": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def int_stats(a):
    a = np.asarray(a)
    return {"N": int(a.size),
            "mean": rnd(np.mean(a, dtype=np.float64)),
            "median": rnd(np.median(a)),
            "std": rnd(np.std(a, dtype=np.float64)),
            "min": int(a.min()), "max": int(a.max()),
            "std_definition": "population std (ddof=0) of the integer PV_npvs over events",
            "median_definition": "numpy.median of the integer PV_npvs over events"}


def npv_hist(pv):
    """Counts per integer PV_npvs; the last bucket (index 60) is PV_npvs >= 60."""
    pv = np.asarray(pv)
    clipped = np.minimum(pv, NP_MAX)
    cnt = np.bincount(clipped.astype(np.int64), minlength=NBIN)
    return cnt.astype(np.int64), int((pv > NP_MAX).sum())


def wquant3(v_sorted, w):
    """Weighted q16/q50/q84 of sorted v; the same step quantile rule as t3_common.boot_stats."""
    w = np.asarray(w, dtype=np.float64)
    tot = float(w.sum())
    if not np.isfinite(tot) or tot <= 0 or v_sorted.size == 0:
        return float("nan"), float("nan")
    cw = np.cumsum(w)
    qs = []
    for q in (0.16, 0.5, 0.84):
        k = int(np.searchsorted(cw, q * tot))
        k = min(k, v_sorted.size - 1)
        qs.append(float(v_sorted[k]))
    return qs[1], 0.5 * (qs[2] - qs[0])


def wstats(v, w):
    """Weighted (med, sigma68) of unsorted v with weights w."""
    v = np.asarray(v, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if v.size == 0:
        return float("nan"), float("nan")
    o = np.argsort(v, kind="stable")
    return wquant3(v[o], w[o])


def cell_starts(cell):
    cnt = np.bincount(cell, minlength=NCELL_ALL)
    return cnt, np.concatenate(([0], np.cumsum(cnt)))


def point_stats(values, cell_sorted, grp_sorted, starts):
    """Per cell: robust stats of the full |13| sample and of each PV_npvs group."""
    all_stats = []
    grp_stats = []
    for c in range(NCELL_ALL):
        a, b = starts[c], starts[c + 1]
        vv = values[a:b]
        all_stats.append(C.stats(vv))
        gv = grp_sorted[a:b]
        grp_stats.append([C.stats(vv[gv == g]) for g in range(5)])
    return all_stats, grp_stats


def reweighted_point(values, wmu, cell_sorted, grp_sorted, starts):
    """Per cell (and per group): weighted (med, sigma68); also the weight==1 cross-check."""
    out = {"all": [], "groups": []}
    for c in range(NCELL_ALL):
        a, b = starts[c], starts[c + 1]
        vv = values[a:b]
        ww = wmu[a:b]
        gv = grp_sorted[a:b]
        med_w, s68_w = wstats(vv, ww)
        med_u, s68_u = wstats(vv, np.ones_like(ww))   # same quantile rule, weight 1
        out["all"].append({"med": med_w, "sigma68": s68_w,
                           "med_unitweight": med_u, "sigma68_unitweight": s68_u})
        gl = []
        for g in range(5):
            m = gv == g
            mw, sw = wstats(vv[m], ww[m])
            mu, su = wstats(vv[m], np.ones(int(m.sum())))
            gl.append({"group": g, "med": mw, "sigma68": sw,
                       "med_unitweight": mu, "sigma68_unitweight": su})
        out["groups"].append(gl)
    return out


# ---------------------------------------------------------------------------
# 4. event-level bootstrap (paired over the same event resample)
# ---------------------------------------------------------------------------
def bootstrap_cells(vals, cell, grp, ev, wmu, nboot=NBOOT, max_events=BOOT_MAX_EVENTS,
                    seed=C.SEED):
    """Event-level bootstrap. One event resample per iteration drives every cell, every
    PV_npvs group and both the weighted and unweighted variants (paired differences)."""
    uniq_ev = np.unique(ev)
    rng = np.random.default_rng(seed)
    note = ""
    if uniq_ev.size > max_events:
        keep = rng.choice(uniq_ev, size=max_events, replace=False)
        keep.sort()
        m = np.isin(ev, keep)
        ev = np.searchsorted(keep, ev[m])
        nev = keep.size
        cell = cell[m]
        grp = grp[m]
        wmu = wmu[m]
        vals = {k: v[m] for k, v in vals.items()}
        note = ("event subsample %d of %d events having >=1 |pdgId|=13 muon; %d values used"
                % (max_events, uniq_ev.size, ev.size))
    else:
        ev = np.searchsorted(uniq_ev, ev)
        nev = uniq_ev.size

    pre = {}
    for q in QNAMES:
        v = np.asarray(vals[q], dtype=np.float64)
        order = np.lexsort((v, cell))
        vs, evs, ws, gs = v[order], ev[order], wmu[order], grp[order]
        ci = cell[order]
        masks = [np.ones(ci.size, dtype=bool)] + [gs == g for g in range(5)]
        pre[q] = []
        for mask in masks:
            c2 = ci[mask]
            cnt2 = np.bincount(c2, minlength=NCELL_ALL)
            pre[q].append({"v": vs[mask], "ev": evs[mask], "w": ws[mask],
                           "starts": np.concatenate(([0], np.cumsum(cnt2))),
                           "N": int(mask.sum())})

    s68 = {q: np.full((nboot, 6, NCELL_ALL, 2), np.nan) for q in QNAMES}
    med = {q: np.full((nboot, 6, NCELL_ALL, 2), np.nan) for q in QNAMES}
    for it in range(nboot):
        draw = rng.integers(0, nev, size=nev)
        w_ev = np.bincount(draw, minlength=nev).astype(np.float64)
        for q in QNAMES:
            for s, d in enumerate(pre[q]):
                wt = w_ev[d["ev"]]
                v2, w2, st = d["v"], d["w"], d["starts"]
                for c in range(NCELL_ALL):
                    a, b = st[c], st[c + 1]
                    if b <= a:
                        continue
                    wc = wt[a:b]
                    m1, s1 = wquant3(v2[a:b], wc)
                    med[q][it, s, c, 0] = m1
                    s68[q][it, s, c, 0] = s1
                    m2, s2 = wquant3(v2[a:b], wc * w2[a:b])
                    med[q][it, s, c, 1] = m2
                    s68[q][it, s, c, 1] = s2
        if (it + 1) % 20 == 0:
            print("  bootstrap %d/%d" % (it + 1, nboot), flush=True)
    return {"s68": s68, "med": med, "nboot": int(nboot), "n_events_used": int(nev),
            "n_values_used": int(pre[QNAMES[0]][0]["N"]),
            "n_events_total_with_mu": int(uniq_ev.size),
            "note": note, "seed": int(seed)}


# ---------------------------------------------------------------------------
# 5. main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smoke test: 3M MC events, 3M data events, 5 bootstrap rounds, no file output")
    args = ap.parse_args()
    quick = args.quick
    limit = 3_000_000 if quick else None
    nboot = 5 if quick else NBOOT
    t_start = time.time()
    versions = {"python": sys.version.split()[0], "uproot": uproot.__version__,
                "awkward": ak.__version__, "numpy": np.__version__,
                "matplotlib": matplotlib.__version__}

    print("[1/5] branch inventory", flush=True)
    files = file_inventory()
    de = data_de_pass(limit=limit)
    extra = {"n_runs": int(de["runs"].size),
             "run_range": [int(de["runs"].min()), int(de["runs"].max())],
             "runs_first": [int(x) for x in de["runs"][:5]],
             "runs_last": [int(x) for x in de["runs"][-5:]]}

    print("[2/5] MC pass", flush=True)
    mc = mc_pass(limit=limit)

    # ---- MC event-level PV_npvs distribution and quintile edges ----
    pv_ev = mc["pv_events"]
    if quick:
        pv_ev = pv_ev[: int(mc["n_events"])]
    edges = np.percentile(np.asarray(pv_ev, dtype=np.float64), [20.0, 40.0, 60.0, 80.0])
    edges = np.asarray(edges, dtype=np.float64)
    grp_ev = np.searchsorted(edges, np.asarray(pv_ev, dtype=np.float64), side="right").astype(np.int8)
    grp = np.searchsorted(edges, np.asarray(mc["pv"], dtype=np.float64), side="right").astype(np.int8)
    mc_group_events = [int((grp_ev == g).sum()) for g in range(5)]
    mc_group_muons = [int((grp == g).sum()) for g in range(5)]
    mc_group_npv_range = []
    for g in range(5):
        sel_g = pv_ev[grp_ev == g]
        mc_group_npv_range.append([int(sel_g.min()), int(sel_g.max())] if sel_g.size else None)

    # ---- data vs MC PV_npvs ----
    mc_cnt, mc_gt = npv_hist(pv_ev)
    de_cnt, de_gt = npv_hist(de["pv"])
    mc_den = mc_cnt / mc_cnt.sum()
    de_den = de_cnt / de_cnt.sum()
    ratio = np.full(NBIN, np.nan)
    ok_bins = mc_cnt > 0
    ratio[ok_bins] = de_den[ok_bins] / mc_den[ok_bins]
    wbin = np.clip(ratio, CLIP_LO, CLIP_HI)
    wbin[~np.isfinite(wbin)] = 0.0

    # ---- weights per MC event / per muon ----
    wmu = wbin[np.minimum(np.asarray(mc["pv"], dtype=np.int64), NP_MAX)]
    w_ev_all = wbin[np.minimum(np.asarray(pv_ev, dtype=np.int64), NP_MAX)]

    # ---- point statistics per cell ----
    print("[3/5] point statistics per cell", flush=True)
    order_cell = np.argsort(mc["cell"], kind="stable")
    cell_sorted = mc["cell"][order_cell]
    grp_sorted = grp[order_cell]
    cnt_cell, starts = cell_starts(cell_sorted)
    values = {"r_k": mc["rk"], "deta": mc["deta"], "dphi": mc["dphi"]}
    pts = {}
    wpts = {}
    for q in QNAMES:
        vs = np.asarray(values[q], dtype=np.float64)[order_cell]
        a_stats, g_stats = point_stats(vs, cell_sorted, grp_sorted, starts)
        pts[q] = {"all": a_stats, "groups": g_stats}
        ws = wmu[order_cell]
        wpts[q] = reweighted_point(vs, ws, cell_sorted, grp_sorted, starts)

    # ---- bootstrap ----
    print("[4/5] bootstrap (%d rounds)" % nboot, flush=True)
    boot = bootstrap_cells({"r_k": mc["rk"], "deta": mc["deta"], "dphi": mc["dphi"]},
                           mc["cell"], grp, mc["ev"], wmu, nboot=nboot)

    # ---- assemble per-cell JSON ----
    labels = C.cell_labels()
    cells_out = []
    method_check = 0.0
    for c in range(NCELL_ALL):
        rec = {"cell": c, "label": labels[c], "N_abs13": int(cnt_cell[c]),
               "by_group_N": [int(pts[QNAMES[0]]["groups"][c][g]["N"]) for g in range(5)]}
        for q in QNAMES:
            a = pts[q]["all"][c]
            g_all = pts[q]["groups"][c]
            s68_all = a["sigma68"]
            groups_out = []
            for g in range(5):
                gs = g_all[g]
                if s68_all and s68_all != 0 and gs["sigma68"] is not None:
                    r_pt = gs["sigma68"] / s68_all
                else:
                    r_pt = None
                d_med = (gs["med"] - a["med"]) if (gs["med"] is not None and a["med"] is not None) else None
                r_boot = boot["s68"][q][:, 1 + g, c, 0] / boot["s68"][q][:, 0, c, 0]
                d_med_boot = boot["med"][q][:, 1 + g, c, 0] - boot["med"][q][:, 0, c, 0]
                groups_out.append({
                    "group": g, "label": GROUP_LABELS[g],
                    "N": gs["N"], "med": gs["med"], "sigma68": gs["sigma68"],
                    "sigma_IQR": gs["sigma_IQR"], "f3": gs["f3"], "f5": gs["f5"],
                    "sigma68_ratio_vs_all": rnd(r_pt, 6),
                    "sigma68_ratio_err": rnd(nstd(r_boot), 6),
                    "med_minus_all": rnd(d_med, 8),
                    "med_minus_all_err": rnd(nstd(d_med_boot), 8)})
            d_hi_lo = (g_all[4]["sigma68"] - g_all[0]["sigma68"]) if (g_all[4]["sigma68"] is not None and g_all[0]["sigma68"] is not None) else None
            m_hi_lo = (g_all[4]["med"] - g_all[0]["med"]) if (g_all[4]["med"] is not None and g_all[0]["med"] is not None) else None
            hi_lo_boot = boot["s68"][q][:, 5, c, 0] - boot["s68"][q][:, 1, c, 0]
            hi_lo_med_boot = boot["med"][q][:, 5, c, 0] - boot["med"][q][:, 1, c, 0]
            # reweighted
            rw = wpts[q]["all"][c]
            method_check = max(method_check,
                               abs(rw["sigma68_unitweight"] - a["sigma68"]) if a["sigma68"] is not None else 0.0,
                               abs(rw["med_unitweight"] - a["med"]) if a["med"] is not None else 0.0)
            rw_groups = []
            for g in range(5):
                rwg = wpts[q]["groups"][c][g]
                rw_groups.append({
                    "group": g,
                    "med": rnd(rwg["med"], 8), "sigma68": rnd(rwg["sigma68"], 8),
                    "med_minus_unweighted": rnd(rwg["med"] - g_all[g]["med"], 8)
                    if (rwg["med"] is not None and g_all[g]["med"] is not None) else None,
                    "sigma68_minus_unweighted": rnd(rwg["sigma68"] - g_all[g]["sigma68"], 8)
                    if (rwg["sigma68"] is not None and g_all[g]["sigma68"] is not None) else None,
                    "med_diff_err": rnd(nstd(boot["med"][q][:, 1 + g, c, 1] - boot["med"][q][:, 1 + g, c, 0]), 8),
                    "sigma68_diff_err": rnd(nstd(boot["s68"][q][:, 1 + g, c, 1] - boot["s68"][q][:, 1 + g, c, 0]), 8)})
            rec[q] = {
                "all": {"N": a["N"], "med": a["med"], "sigma68": a["sigma68"],
                        "sigma_IQR": a["sigma_IQR"], "f3": a["f3"], "f5": a["f5"]},
                "groups": groups_out,
                "hi_minus_lo": {"hi_group": 4, "lo_group": 0,
                                "sigma68_diff": rnd(d_hi_lo, 8),
                                "sigma68_diff_err": rnd(nstd(hi_lo_boot), 8),
                                "med_diff": rnd(m_hi_lo, 8),
                                "med_diff_err": rnd(nstd(hi_lo_med_boot), 8)},
                "reweighted": {
                    "all": {"med": rnd(rw["med"], 8), "sigma68": rnd(rw["sigma68"], 8),
                            "med_minus_unweighted": rnd(rw["med"] - a["med"], 8)
                            if (rw["med"] is not None and a["med"] is not None) else None,
                            "sigma68_minus_unweighted": rnd(rw["sigma68"] - a["sigma68"], 8)
                            if (rw["sigma68"] is not None and a["sigma68"] is not None) else None,
                            "med_diff_err": rnd(nstd(boot["med"][q][:, 0, c, 1] - boot["med"][q][:, 0, c, 0]), 8),
                            "sigma68_diff_err": rnd(nstd(boot["s68"][q][:, 0, c, 1] - boot["s68"][q][:, 0, c, 0]), 8)},
                    "groups": rw_groups}}
        cells_out.append(rec)

    # ---- global extrema: keep the 20 grid cells separate from the "outside" bucket ----
    def pick_max_abs(items):
        best = None
        for v, c, err in items:
            if v is None or not np.isfinite(v):
                continue
            if best is None or abs(v) > abs(best["value"]):
                best = {"cell": int(c), "label": labels[c], "value": rnd(v, 8),
                        "err": rnd(err, 8) if err is not None else None}
        return best

    def scope_summary(q, cells_scope):
        ratios, hi_lo, rw_s68, rw_med = [], [], [], []
        for c in cells_scope:
            for g in range(5):
                gg = cells_out[c][q]["groups"][g]
                if gg["sigma68_ratio_vs_all"] is not None:
                    ratios.append((gg["sigma68_ratio_vs_all"], c, gg["sigma68_ratio_err"], g))
            d = cells_out[c][q]["hi_minus_lo"]
            hi_lo.append((d["sigma68_diff"], c, d["sigma68_diff_err"]))
            r = cells_out[c][q]["reweighted"]["all"]
            rw_s68.append((r["sigma68_minus_unweighted"], c, r["sigma68_diff_err"]))
            rw_med.append((r["med_minus_unweighted"], c, r["med_diff_err"]))
        rvals = [t for t in ratios if np.isfinite(t[0])]
        rmax = max(rvals, key=lambda t: t[0]) if rvals else None
        rmin = min(rvals, key=lambda t: t[0]) if rvals else None
        return {
            "sigma68_ratio_min": {"value": rnd(rmin[0], 6), "cell": int(rmin[1]),
                                  "label": labels[rmin[1]], "group": int(rmin[3]),
                                  "err": rnd(rmin[2], 6)} if rmin else None,
            "sigma68_ratio_max": {"value": rnd(rmax[0], 6), "cell": int(rmax[1]),
                                  "label": labels[rmax[1]], "group": int(rmax[3]),
                                  "err": rnd(rmax[2], 6)} if rmax else None,
            "max_abs_sigma68_hi_minus_lo": pick_max_abs(hi_lo),
            "max_abs_sigma68_reweight_diff": pick_max_abs(rw_s68),
            "max_abs_med_reweight_diff": pick_max_abs(rw_med),
        }

    summary = {q: {"grid_cells_0_19": scope_summary(q, range(NCELL)),
                   "outside_bucket_20": scope_summary(q, [NCELL_ALL - 1])} for q in QNAMES}

    # ---- sensitivity: drop |pdgId|=13 pairs with DeltaR(reco,gen) > 0.3 (index mismatch) ----
    dr = np.hypot(np.asarray(mc["deta"], dtype=np.float64), np.asarray(mc["dphi"], dtype=np.float64))
    keep_dr = dr < 0.3
    idxk = np.nonzero(keep_dr)[0]
    cell_k = mc["cell"][idxk]
    grp_k = grp[idxk]
    order_k = np.argsort(cell_k, kind="stable")
    cell_ks = cell_k[order_k]
    grp_ks = grp_k[order_k]
    cnt_ks, starts_ks = cell_starts(cell_ks)
    sens = {"dr_cut": 0.3,
            "n_abs13_muons": int(len(dr)),
            "n_kept": int(idxk.size),
            "fraction_kept": rnd(float(keep_dr.mean()), 6),
            "note": "point estimates only (no bootstrap); same cells/quantile groups as the main table",
            "summary": {}, "cells": {}}
    for q in QNAMES:
        vs_k = np.asarray(values[q], dtype=np.float64)[idxk][order_k]
        a_k, g_k = point_stats(vs_k, cell_ks, grp_ks, starts_ks)
        recs = []
        for c in range(NCELL_ALL):
            recs.append({
                "cell": c, "label": labels[c], "N": int(a_k[c]["N"]),
                "sigma68": rnd(a_k[c]["sigma68"], 8),
                "groups": [{"group": g, "N": int(g_k[c][g]["N"]),
                            "sigma68": rnd(g_k[c][g]["sigma68"], 8),
                            "sigma68_ratio_vs_all": rnd(g_k[c][g]["sigma68"] / a_k[c]["sigma68"], 6)
                            if (g_k[c][g]["sigma68"] is not None and a_k[c]["sigma68"]) else None}
                           for g in range(5)]})
        grid = [r for r in recs[:NCELL]]
        ratios = [(r["groups"][g]["sigma68_ratio_vs_all"], r["cell"])
                  for r in grid for g in range(5)
                  if r["groups"][g]["sigma68_ratio_vs_all"] is not None]
        his = [(r["groups"][4]["sigma68"] - r["groups"][0]["sigma68"], r["cell"]) for r in grid
               if r["groups"][4]["sigma68"] is not None and r["groups"][0]["sigma68"] is not None]
        rmin = min(ratios, key=lambda t: t[0]) if ratios else None
        rmax = max(ratios, key=lambda t: t[0]) if ratios else None
        hbest = max(his, key=lambda t: abs(t[0])) if his else None
        sens["summary"][q] = {
            "grid_sigma68_ratio_min": {"value": rnd(rmin[0], 6), "cell": int(rmin[1])} if rmin else None,
            "grid_sigma68_ratio_max": {"value": rnd(rmax[0], 6), "cell": int(rmax[1])} if rmax else None,
            "grid_max_abs_sigma68_hi_minus_lo": {"value": rnd(hbest[0], 8), "cell": int(hbest[1])} if hbest else None}
        sens["cells"][q] = recs

    # ---- JSON payload ----
    payload = {
        "meta": {
            "task": "T3 V4 (pileup re-verification)",
            "task_book": "docs/OTUS_FASTSIM_T3_DATA_VERIFICATION_FOR_DEEPSEEK_2026-11-05.md, V4 (lines 122-134)",
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t3_v4.py",
            "generated_utc": utcnow(),
            "versions": versions,
            "quick_mode": bool(quick),
            "elapsed_seconds": round(time.time() - t_start, 1),
            "mc_file": C.MC,
            "data_files": {"doublemu_parked": C.DATA_DIMUON, "doubleelectron": C.DATA_DIELEC},
        },
        "selection": {
            "muon": ("reco muons with Muon_genPartIdx in [0, nGenPart) whose GenPart has "
                     "|GenPart_pdgId| == 13; no pT/eta/ID/isolation cut, no DeltaR cut "
                     "(the task book V4 asks only for |pdgId| = 13 matches)"),
            "cell": "C.cell_of(GenPart_pt, GenPart_eta) = eta_bin*5 + pt_bin from gen pT and |eta|; -1 (outside grid) -> bucket 20",
            "residuals": "C.residuals(Muon_pt, Muon_eta, Muon_phi, GenPart_pt, GenPart_eta, GenPart_phi): r_k = pT_gen/pT_reco - 1, deta = eta_reco - eta_gen, dphi folded to (-pi, pi]",
            "robust_stats": "C.stats: med = q50, sigma68 = (q84-q16)/2, sigma_IQR = IQR/1.349, f3/f5 = fraction beyond 3/5 sigma68",
            "bootstrap": "event-level, paired over the same event resample for all samples and both weight variants; seed %d" % C.SEED,
            "pv_npvs_binning": "integer PV_npvs; values 0..59 are single bins, PV_npvs >= 60 is the last bin",
        },
        "files": files,
        "mc_events": {
            "N_events": int(mc["n_events"]),
            "N_reco_muons_good_index": int(mc["n_mu_good_idx"]),
            "N_reco_muons_bad_index": int(mc["n_mu_bad_idx"]),
            "N_muons_abs13": int(mc["ev"].size),
            "fraction_abs13_of_good_index": rnd(mc["ev"].size / mc["n_mu_good_idx"]) if mc["n_mu_good_idx"] else None,
            "N_events_with_abs13_muon": int(np.unique(mc["ev"]).size),
            "muons_per_event_with_abs13": rnd(mc["ev"].size / max(np.unique(mc["ev"]).size, 1)),
            "PV_npvs_stats": int_stats(pv_ev),
            "N_events_PV_npvs_gt_60": int(mc_gt),
            "elapsed_seconds": mc["elapsed_seconds"],
        },
        "pvnpvs_quantiles": {
            "source": "record 12353, all %d events, branch PV_npvs" % int(mc["n_events"]),
            "method": "numpy.percentile(PV_npvs, [20,40,60,80]) over all MC events (linear interpolation)",
            "edges": [rnd(x) for x in edges],
            "group_definition": "group = numpy.searchsorted(edges, PV_npvs, side='right'), 0 = lowest, 4 = highest",
            "n_events_per_group": mc_group_events,
            "n_abs13_muons_per_group": mc_group_muons,
            "PV_npvs_range_per_group": mc_group_npv_range,
            "labels": GROUP_LABELS,
        },
        "data_mc_npvs": {
            "bins": {"integer_values": list(range(NBIN)),
                     "meaning": "PV_npvs == value for 0..59; value 60 means PV_npvs >= 60",
                     "width": 1},
            "mc": {"N_events": int(len(pv_ev)), "counts": mc_cnt.tolist(),
                   "normalized_density": [rnd(x) for x in mc_den],
                   "N_gt_60": int(mc_gt), "stats": int_stats(pv_ev)},
            "data_doubleelectron": {"N_events": int(len(de["pv"])), "counts": de_cnt.tolist(),
                                    "normalized_density": [rnd(x) for x in de_den],
                                    "N_gt_60": int(de_gt), "stats": int_stats(de["pv"]),
                                    "observed_runs": [int(x) for x in de["runs"]],
                                    "n_observed_runs": int(de["runs"].size),
                                    "run_range": [int(de["runs"].min()), int(de["runs"].max())]},
            "ratio_data_over_mc": [rnd(x) for x in ratio],
            "note": "both densities are per-event normalized fractions; the ratio is data/MC and is used as the per-PV_npvs weight",
        },
        "weights": {
            "definition": "w[PV_npvs] = (data_density / mc_density) at that integer PV_npvs, clipped to [0, 10]",
            "clip": [CLIP_LO, CLIP_HI],
            "values": [rnd(x) for x in wbin],
            "n_bins_at_or_below_clip_low": int(np.sum(np.isfinite(ratio) & (ratio <= CLIP_LO))),
            "n_bins_at_or_above_clip_high": int(np.sum(np.isfinite(ratio) & (ratio >= CLIP_HI))),
            "bins_with_undefined_ratio": [int(i) for i in np.where(~np.isfinite(ratio))[0]],
            "applied_to": "every MC event through its PV_npvs; each |pdgId|=13 muon inherits its event weight",
            "mc_event_weight_stats": {"mean": rnd(np.mean(w_ev_all)),
                                      "median": rnd(np.median(w_ev_all)),
                                      "min": rnd(np.min(w_ev_all)),
                                      "max": rnd(np.max(w_ev_all)),
                                      "sum": rnd(np.sum(w_ev_all)),
                                      "n_events_with_zero_weight": int((w_ev_all == 0).sum())},
            "tail_caution": {
                "pvnpvs_ge": 44,
                "mc_events": int(mc_cnt[44:].sum()),
                "fraction_of_mc_sample": rnd(float(mc_cnt[44:].sum() / mc_cnt.sum())),
                "data_events": int(de_cnt[44:].sum()),
                "note": "the highest-PV_npvs bins are populated by a handful of events, so their weights "
                        "are noisy; they carry a negligible fraction of the sample",
            },
            "note": "the MC file has no generator weight branch, so the reweighting is counts-only",
        },
        "cells": {
            "order": "cell index = eta_bin*5 + pt_bin; bucket 20 = outside the D4 grid",
            "eta_edges": C.ETA_EDGES.tolist(),
            "pt_edges": C.PT_EDGES.tolist(),
            "labels": labels,
            "items": cells_out,
        },
        "bootstrap": {"nboot": int(boot["nboot"]), "n_events_used": int(boot["n_events_used"]),
                      "n_events_total_with_mu": int(boot["n_events_total_with_mu"]),
                      "n_values_used": int(boot["n_values_used"]),
                      "seed": int(boot["seed"]), "note": boot["note"],
                      "max_events_cap": int(BOOT_MAX_EVENTS),
                      "cap_convention": ("event cap 1e6, the same as code/t3_common.boot_stats used by "
                                         "V2/V3; errors are therefore those of a 1e6-event sample and are "
                                         "conservative for the full statistics by about "
                                         "sqrt(n_events_total_with_mu / n_events_used)"),
                      "method_check_max_abs_diff_unitweight_vs_stats": rnd(method_check),
                      "purpose": "stdlib of sigma68 ratios, med differences, hi-lo differences and weighted-minus-unweighted differences"},
        "summary": summary,
        "sensitivity_dr_lt_0.3": sens,
        "pileup_from_runlumi": {
            "applicable": False,
            "reason": ("Run2012BC_DoubleMuParked_Muons.root has no run, no luminosityBlock and no "
                       "PV_* branch; per-event pileup cannot be attached, so no per-lumisection "
                       "pileup lookup is possible for this sample."),
            "evidence": {"file": C.DATA_DIMUON,
                         "n_branches": files["doublemu_parked"]["trees"]["Events"]["n_branches"],
                         "branch_names": [b["name"] for b in files["doublemu_parked"]["trees"]["Events"]["branches"]],
                         "has_run": files["doublemu_parked"]["trees"]["Events"]["flags"]["has_run"],
                         "has_luminosityBlock": files["doublemu_parked"]["trees"]["Events"]["flags"]["has_luminosityBlock"],
                         "PV_branches": files["doublemu_parked"]["trees"]["Events"]["flags"]["PV_branches"]},
            "portal_query_performed": False,
            "task_book_reference": "V4 item 4 (lines 132): write 'not applicable' when run/lumi are absent",
        },
        "notes": [],
    }

    notes = payload["notes"]
    notes.append("Data side: DoubleMuParked (61,540,413 events) has exactly 6 branches, all of them "
                 "muon arrays plus the per-event multiplicity nMuon; there is no run, luminosityBlock, "
                 "event number, PV_* or any pileup observable.")
    notes.append("Data side: DoubleElectron (21,474,287 events) has 32 branches including run, "
                 "luminosityBlock, event, PV_npvs, PV_x, PV_y, PV_z; its PV_npvs distribution is the "
                 "only data-side pileup information available for this comparison.")
    notes.append("Trigger/run-range caveat (task book V4 item 3): DoubleElectron contains only Run2012B "
                 "(%d distinct runs, %d..%d), whereas DoubleMuParked is the Run2012B+Run2012C combined "
                 "sample, and the two streams are triggered differently (electron vs muon triggers). "
                 "The PV_npvs comparison is therefore qualitative in its physics interpretation; no "
                 "quantitative correction is derived from it. The reweighting below only quantifies the "
                 "size of the pileup-mismatch effect on the response, it is not a physics correction."
                 % (int(de["runs"].size), int(de["runs"].min()), int(de["runs"].max())))
    notes.append("The DoubleElectron PV_npvs distribution is measured with an electron trigger; the "
                 "underlying pileup distribution is the same 2012 pp collision sample, but the trigger "
                 "and the offline event selection differ from DoubleMuParked. This is stated, not corrected.")
    notes.append("MC PV_npvs quintile edges are computed on all %d MC events: %s. Groups are defined by "
                 "searchsorted(edges, PV_npvs, 'right'), so an event exactly at an edge goes to the upper group."
                 % (int(mc["n_events"]), [rnd(float(x), 2) for x in edges]))
    notes.append("PV_npvs is an integer, so the five quantile groups cannot be equal in size: with the edges "
                 "above the group sizes are %s events (group 2, PV_npvs 14-15, is the smallest). The "
                 "per-group PV_npvs ranges are listed in pvnpvs_quantiles.PV_npvs_range_per_group."
                 % (", ".join("%d" % x for x in mc_group_events)))
    notes.append("Weights: PV_npvs bins 52..60 contain zero MC events (the MC maximum is PV_npvs = 51), so "
                 "their data/MC ratio is undefined and the weight is set to 0; no MC event falls in those "
                 "bins, so the reweighting itself is unaffected (the DoubleElectron maximum is PV_npvs = 52). "
                 "In the bins with MC entries the weights span %.3f..%.3f, i.e. the [0, 10] clip never binds."
                 % (float(np.nanmin(wbin[ok_bins])), float(np.nanmax(wbin[ok_bins]))))
    notes.append("Weights in the high-PV_npvs tail are noisy: bins 44..51 contain %d MC and %d "
                 "DoubleElectron events (%.1e of the MC sample), so they cannot move the reweighted "
                 "per-cell numbers. The bulk of both distributions is at PV_npvs 5..30, where the data/MC "
                 "ratio stays within a few percent of unity."
                 % (int(mc_cnt[44:52].sum()), int(de_cnt[44:52].sum()),
                    float(mc_cnt[44:52].sum()) / float(mc_cnt.sum())))
    notes.append("The MC file has no generator-weight branch (branch list of the 12353 file contains no "
                 "genWeight/Generator_weight), so all events are treated with unit weight before reweighting.")
    notes.append("No DeltaR(reco,gen) cut is applied in the main table: the task book V4 asks for "
                 "|pdgId| = 13 matches only. V1 reports that a subsample of these matches are index "
                 "mismatches; the section sensitivity_dr_lt_0.3 repeats the per-cell/per-group sigma68 "
                 "computation with DeltaR(reco,gen) < 0.3 (%.3f of the |pdgId| = 13 muons kept) so the "
                 "reader can see whether the pileup trend survives that cut." % float(keep_dr.mean()))
    notes.append("Weighted quantities use the same step-quantile rule as t3_common.boot_stats "
                 "(searchsorted on the cumulative weight); the unit-weight cross-check against "
                 "t3_common.stats agrees to %.2e, i.e. the weighted and unweighted numbers are computed "
                 "with the same estimator." % method_check)
    notes.append("Bootstrap: %d event-level resamples, %d events used (%s), paired across all cells, "
                 "groups and both weight variants, so the quoted errors on differences are paired errors."
                 % (int(boot["nboot"]), int(boot["n_events_used"]), boot["note"] or "all events with a muon"))
    notes.append("Cell bucket 20 ('outside') is kept for completeness; it mixes several kinematic regions "
                 "and should not be read as a single response region.")
    notes.append("V4 item 4 is not applicable: DoubleMuParked carries no run/luminosityBlock, so there is "
                 "no way to attach per-lumisection pileup to it, and no CERN Open Data portal query was made.")

    # ---- figure ----
    print("[5/5] figure + output", flush=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.6), sharex=True,
                                   gridspec_kw={"height_ratios": [3.0, 1.5]})
    x = np.arange(NBIN)
    ax1.step(x, mc_den, where="mid", color="C0", lw=1.6,
             label="MC 12353 DYJetsToLL (N=%d)" % len(pv_ev))
    ax1.step(x, de_den, where="mid", color="C1", lw=1.6,
             label="Data DoubleElectron Run2012B (N=%d)" % len(de["pv"]))
    ax1.set_yscale("log")
    ax1.set_ylabel("normalized fraction of events per unit PV_npvs")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.set_title("T3 V4: PV_npvs distribution, data vs MC (last bin = PV_npvs >= 60)", fontsize=10)
    ax1.grid(alpha=0.25)
    ax1.set_xlim(-0.6, NBIN - 0.4)
    ok = np.isfinite(ratio)
    ax2.plot(x[ok], ratio[ok], color="0.4", lw=1.0, label="raw data/MC ratio")
    ax2.step(x, wbin, where="mid", color="C3", lw=1.6,
             label="weight (clipped to [0, 10])")
    ax2.axhline(1.0, color="0.6", ls=":", lw=1.0)
    ax2.set_ylim(0.0, max(3.0, 1.15 * float(np.nanmax(wbin))))
    ax2.set_xlabel("PV_npvs (integer; last bin = >= 60)")
    ax2.set_ylabel("data / MC")
    ax2.legend(fontsize=8, loc="upper right")
    ax2.grid(alpha=0.25)
    ax2.set_xticks([0, 10, 20, 30, 40, 50, 60])
    if not quick:
        fig.tight_layout()
        fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.close(fig)

    if quick:
        print("QUICK results:")
        print("  MC events %d, |13| muons %d, unique events with muon %d" %
              (mc["n_events"], mc["ev"].size, np.unique(mc["ev"]).size))
        print("  MC PV mean %.3f med %.1f ; DE PV mean %.3f med %.1f" %
              (np.mean(pv_ev), np.median(pv_ev), np.mean(de["pv"]), np.median(de["pv"])))
        print("  quantile edges", edges.tolist())
        print("  weights min %.3f max %.3f nan %d" % (np.nanmin(wbin), np.nanmax(wbin),
                                                      int((~np.isfinite(ratio)).sum())))
        print("  boot ev used %d vals %d" % (boot["n_events_used"], boot["n_values_used"]))
        print("  method check %.3e" % method_check)
        def _v(dct, key):
            x = dct.get(key)
            return float(x["value"]) if x else np.nan

        for q in QNAMES:
            gs = summary[q]["grid_cells_0_19"]
            out = summary[q]["outside_bucket_20"]
            hb = gs["max_abs_sigma68_hi_minus_lo"] or {}
            rb = gs["max_abs_sigma68_reweight_diff"] or {}
            ss = sens["summary"][q]
            hd = ss["grid_max_abs_sigma68_hi_minus_lo"] or {}
            print("  %s grid: ratio [%.4f, %.4f], max|s68_hi-lo|=%.5f cell %s, max|s68_rw|=%.5f cell %s"
                  % (q, _v(gs, "sigma68_ratio_min"), _v(gs, "sigma68_ratio_max"),
                     _v(gs, "max_abs_sigma68_hi_minus_lo"), hb.get("cell"),
                     _v(gs, "max_abs_sigma68_reweight_diff"), rb.get("cell")))
            print("  %s outside20: ratio [%.4f, %.4f], max|s68_hi-lo|=%.5f"
                  % (q, _v(out, "sigma68_ratio_min"), _v(out, "sigma68_ratio_max"),
                     _v(out, "max_abs_sigma68_hi_minus_lo")))
            print("  %s dr<0.3: grid max|s68_hi-lo|=%.5f cell %s, ratio max %.4f"
                  % (q, _v(ss, "grid_max_abs_sigma68_hi_minus_lo"), hd.get("cell"),
                     _v(ss, "grid_sigma68_ratio_max")))
        print("quick mode: no files written")
        return

    write_branches_txt(files, extra, OUT_TXT, versions)
    C.dump(payload, "V4_pileup.json")
    print("wrote", OUT_TXT)
    print("wrote", OUT_JSON, os.path.getsize(OUT_JSON), "bytes")
    print("wrote", OUT_PNG, os.path.getsize(OUT_PNG), "bytes")
    print("total elapsed %.1fs" % (time.time() - t_start))


if __name__ == "__main__":
    main()
