# -*- coding: utf-8 -*-
"""Data products for the Upsilon-offset probe (probe; one implementation; sandbox numbers; data only).

Does three things (nothing here is a fit):
 1. extracts SAME-SIGN pairs of the Upsilon range (8.9 to 10.9 GeV) with the muons' impact parameters from the
    open-data ROOT files (copy of ni_extract_ss.py with another range and another output folder: the existing
    script and its products are not touched) -> CACHE/ups_ss_<B|C>.npz
 2. builds, from dimuon_dxy_v1/upsilon_<B|C>.npz (opposite sign) and from (1), the event-level arrays of the pairs the
    Upsilon fit uses (same selection as ho_data.py: exactly two muons, both pT > 3.5, |eta| < 2.4 (cell >= 0), steps
    soft >= 8 / hard >= 13 GeV, cells 2 3 7 8 12 13 17 18, mass in [8.9, 10.9)) -> CACHE/ups_events.npz
 3. histograms in the format of ho_data.npz  h[cell(20), pT-pair bin(14), mass bin(100)]  for OS and SS, all pairs
    and pairs in which BOTH muons have a global track (dxy > -900) -> uo_data_hists.npz

Known answers (written before the first run, 2026-12-08):
  U3f-KA  the "all pairs" histograms equal those of ho_data.npz (Ups_os, Ups_ss), bin by bin.  Pass line (written
          now): in the histograms summed over the pair-pT bins, per (cell, mass bin), the largest |difference| /
          content over bins with content >= 200 is below 0.5 %.  Also reported: the totals, the largest absolute
          difference over all bins, and the largest relative one over all bins with content >= 1.
          Amendment written before any number was seen (the same-sign histograms have no bin with 200 entries, the line
          above is empty for them): for the same-sign histograms the line is  sum |difference| over all bins / total
          < 0.5 %.
          (the pair pT is not stored in dimuon_dxy_v1; it is recomputed from float32 pt and phi.)
Amendment (2026-12-08, for U6): the event arrays also carry q1 (charge of the first muon); histograms unchanged.
usage: python -B uo_data.py
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
CACHE = "D:/otus_program_data/probe_cache/upsilon_offset_2026-12-08"
HO = os.path.join(PROBES, "2026-12-03_heldout_interpolation")
sys.path.insert(0, HO)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
import ho_common as H  # noqa: E402
from dc_common import mass  # noqa: E402
from otus_fastsim.anchors import cells as grid  # noqa: E402

FILES = (("B", "D:/cms_opendata/12365/Run2012B_DoubleMuParked.root"), ("C", "D:/cms_opendata/12366/Run2012C_DoubleMuParked.root"))
LO, HI = 8.9, 10.9
STEP = 1_000_000
PER_MUON = ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge", "Muon_dxy", "Muon_dxyErr")
KEYS = ("m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "dxy1", "dxy2", "dxyErr1", "dxyErr2", "run", "entry")
CELLS = H.ONIA_CELLS


def extract_ss():
    import awkward as ak
    import uproot
    ex = ThreadPoolExecutor(8)
    info_all = {}
    for tag, path in FILES:
        out_path = os.path.join(CACHE, "ups_ss_%s.npz" % tag)
        if os.path.exists(out_path):
            info_all[tag] = {"skipped": "exists"}
            continue
        t0 = time.time()
        tree = uproot.open(path)["Events"]
        acc = {k: [] for k in KEYS}
        for b, rep in tree.iterate(["run", "nMuon"] + list(PER_MUON), step_size=STEP, library="ak", report=True,
                                   decompression_executor=ex, interpretation_executor=ex):
            cnt = ak.to_numpy(b["nMuon"]).astype(np.int64)
            off = np.cumsum(cnt) - cnt
            two = cnt == 2
            i0 = off[two]
            v = {}
            for name in PER_MUON:
                flat = ak.to_numpy(ak.flatten(b[name]))
                assert flat.size == int(cnt.sum())
                v[name] = (flat[i0], flat[i0 + 1])
            run = ak.to_numpy(b["run"])[two]
            entry = int(rep.tree_entry_start) + np.nonzero(two)[0].astype(np.int64)
            q1, q2 = v["Muon_charge"]
            pt1, pt2 = v["Muon_pt"][0].astype(np.float64), v["Muon_pt"][1].astype(np.float64)
            e1, e2 = v["Muon_eta"][0].astype(np.float64), v["Muon_eta"][1].astype(np.float64)
            f1, f2 = v["Muon_phi"][0].astype(np.float64), v["Muon_phi"][1].astype(np.float64)
            keep = (q1.astype(np.int64) * q2.astype(np.int64) > 0) & (pt1 > 3.5) & (pt2 > 3.5) & (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
            m = mass(pt1, e1, f1, pt2, e2, f2)
            s = keep & (m >= LO) & (m < HI)
            acc["m"].append(m[s])
            for k, src in (("pt1", v["Muon_pt"][0]), ("eta1", v["Muon_eta"][0]), ("phi1", v["Muon_phi"][0]), ("pt2", v["Muon_pt"][1]), ("eta2", v["Muon_eta"][1]),
                           ("phi2", v["Muon_phi"][1]), ("dxy1", v["Muon_dxy"][0]), ("dxy2", v["Muon_dxy"][1]), ("dxyErr1", v["Muon_dxyErr"][0]), ("dxyErr2", v["Muon_dxyErr"][1])):
                acc[k].append(src[s].astype(np.float32))
            acc["q1"].append(q1[s].astype(np.int8))
            acc["run"].append(run[s].astype(np.int32))
            acc["entry"].append(entry[s])
        arrs = {k: np.concatenate(a) for k, a in acc.items()}
        np.savez(out_path, **arrs)
        info_all[tag] = {"pairs": int(arrs["m"].size), "seconds": time.time() - t0}
        print("SS %s: %s" % (tag, info_all[tag]), flush=True)
    return info_all


def events(kind):
    """Selected pairs of one sign as a dict of arrays."""
    out = {k: [] for k in ("cell", "m", "pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "ptpair", "dxy1", "dxy2", "run", "q1")}
    for tag in ("B", "C"):
        p = ("D:/otus_program_data/dimuon_dxy_v1/upsilon_%s.npz" % tag) if kind == "os" else os.path.join(CACHE, "ups_ss_%s.npz" % tag)
        with np.load(p) as d:
            g = lambda k: np.asarray(d[k]).astype(np.float64)
            m, pt1, eta1, phi1, pt2, eta2, phi2 = g("m"), g("pt1"), g("eta1"), g("phi1"), g("pt2"), g("eta2"), g("phi2")
            dxy1, dxy2, run, q1 = g("dxy1"), g("dxy2"), np.asarray(d["run"]), g("q1")
        cell = np.asarray(grid.assign(pt1, eta1, pt2, eta2)["cell"])
        steps = (cell >= 0) & (np.minimum(pt1, pt2) >= 8.0) & (np.maximum(pt1, pt2) >= 13.0)
        ed = H.edges("Ups")
        sel = steps & np.isin(cell, CELLS) & (m >= ed[0]) & (m < ed[-1])
        ptp = np.hypot(pt1 * np.cos(phi1) + pt2 * np.cos(phi2), pt1 * np.sin(phi1) + pt2 * np.sin(phi2))
        for k, a in (("cell", cell), ("m", m), ("pt1", pt1), ("eta1", eta1), ("phi1", phi1), ("pt2", pt2), ("eta2", eta2), ("phi2", phi2),
                     ("ptpair", ptp), ("dxy1", dxy1), ("dxy2", dxy2), ("run", run), ("q1", q1)):
            out[k].append(a[sel])
    return {k: np.concatenate(v) for k, v in out.items()}


def hist(ev, restrict):
    ed = H.edges("Ups")
    s = np.ones(ev["m"].size, bool)
    if restrict:
        s = (ev["dxy1"] > -900) & (ev["dxy2"] > -900)
    ipt = np.clip(np.searchsorted(H.PTE, ev["ptpair"][s], side="right") - 1, 0, H.NPT - 1)
    ib = np.clip(np.searchsorted(ed, ev["m"][s], side="right") - 1, 0, ed.size - 2)
    h = np.zeros((20, H.NPT, ed.size - 1))
    np.add.at(h, (ev["cell"][s].astype(int), ipt, ib), 1.0)
    return h


def main():
    t0 = time.time()
    os.makedirs(CACHE, exist_ok=True)
    info = extract_ss()
    EV = {k: events(k) for k in ("os", "ss")}
    np.savez_compressed(os.path.join(CACHE, "ups_events.npz"), **{"%s_%s" % (k, c): a for k, ev in EV.items() for c, a in ev.items()})
    ref = np.load(os.path.join(HO, "ho_data.npz"))
    out, ka = {}, {}
    for k in ("os", "ss"):
        for restrict in (False, True):
            out["%s_%s" % (k, "both_global" if restrict else "all")] = hist(EV[k], restrict)
    for k in ("os", "ss"):
        a, b = out[k + "_all"], ref["Ups_" + k]
        d = a - b
        a2, b2 = a.sum(axis=1), b.sum(axis=1)
        d2 = a2 - b2
        big = b2 >= 200
        nbig = int(big.sum())
        ka[k] = {"total_new": float(a.sum()), "total_stored": float(b.sum()), "largest_abs_difference_all_bins": float(np.abs(d).max()),
                 "largest_rel_difference_bins_ge1": float((np.abs(d) / np.maximum(b, 1))[b >= 1].max()),
                 "summed_over_ptbins": {"largest_rel_difference_content_ge200": float((np.abs(d2)[big] / b2[big]).max()) if nbig else None,
                                        "n_bins_ge200": nbig, "sum_abs_difference_over_total": float(np.abs(d).sum() / b.sum()), "largest_abs_difference": float(np.abs(d2).max())}}
        ka[k]["pass"] = bool((ka[k]["summed_over_ptbins"]["largest_rel_difference_content_ge200"] < 0.005) if k == "os" else (ka[k]["summed_over_ptbins"]["sum_abs_difference_over_total"] < 0.005))
    ka["pass"] = bool(ka["os"]["pass"] and ka["ss"]["pass"])
    fr = {k: {"all": float(out[k + "_all"].sum()), "both_global": float(out[k + "_both_global"].sum())} for k in ("os", "ss")}
    for k in fr:
        fr[k]["fraction_both_global"] = fr[k]["both_global"] / fr[k]["all"]
    np.savez_compressed(os.path.join(HERE, "uo_data_hists.npz"), **out)
    json.dump({"label": "probe; one implementation; sandbox numbers; data only", "ss_extraction": info, "U3f-KA": ka, "pairs": fr,
               "wall_s": time.time() - t0}, open(os.path.join(HERE, "uo_data.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({"U3f-KA": ka, "pairs": fr}, indent=1))


if __name__ == "__main__":
    main()
