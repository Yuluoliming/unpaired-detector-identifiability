# -*- coding: utf-8 -*-
"""D3.2/D3.3 + D4：逐 record 检查约化 NanoAOD 样本文件。

两种来源：
  local  —— data_inventory/samples/<key>（本次下载，或 12353 的 D:\\ 本地副本）
  remote —— EOS HTTP Range 只读（>3 GB 的 record，受 R2 下载上限约束不能下载）

对每个 record 产出：
  data_inventory/branches_<record>.txt
  data_inventory/raw/D3_record<record>_scan.json

remote 且只读前 N 条事例时，计数标 extrapolated=true 并按 num_entries/N 外推。

运行：py -3.10 code\\d3_scan_record.py [record ...]
"""
import json
import os
import sys
import time

import awkward as ak
import numpy as np
import uproot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opendata_api import record  # noqa: E402
from eos_remote import ByteCounter, RangeFile, uri_to_https  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\samples")

ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]

LOCAL = {
    12353: r"D:\cms_opendata\12353\DYJetsToLL.root",
    12361: os.path.join(SAMPLES, "SMHiggsToZZTo4L.root"),
    12362: os.path.join(SAMPLES, "ZZTo4mu.root"),
    12363: os.path.join(SAMPLES, "ZZTo4e.root"),
    12364: os.path.join(SAMPLES, "ZZTo2e2mu.root"),
    12351: os.path.join(SAMPLES, "GluGluToHToTauTau.root"),
    12352: os.path.join(SAMPLES, "VBF_HToTauTau.root"),
}
REMOTE = [12354, 12355, 12356, 12357]
REMOTE_MAX_EVENTS = 2_000_000


def cells(pt, eta):
    pt = np.asarray(pt, dtype=np.float64)
    abseta = np.abs(np.asarray(eta, dtype=np.float64))
    in_e = (abseta >= ETA_EDGES[0]) & (abseta < ETA_EDGES[-1])
    in_p = (pt >= PT_EDGES[0]) & (pt < PT_EDGES[-1])
    hist, _, _ = np.histogram2d(abseta[in_e & in_p], pt[in_e & in_p],
                                bins=[ETA_EDGES, PT_EDGES])
    out = {
        "counts": hist.astype(int).tolist(),
        "eta_edges": ETA_EDGES,
        "pt_edges": PT_EDGES,
        "n_in_grid": int(hist.sum()),
        "underflow_pt": int((pt < PT_EDGES[0]).sum()),
        "overflow_pt": int((pt >= PT_EDGES[-1]).sum()),
        "abseta_overflow": int((abseta >= ETA_EDGES[-1]).sum()),
    }
    if len(pt):
        out["pt_range"] = [float(pt.min()), float(pt.max())]
        out["abseta_range"] = [float(abseta.min()), float(abseta.max())]
    return out


def inspect(recid, source, max_events=None):
    t0 = time.time()
    counter = ByteCounter() if source == "remote" else None
    meta = record(recid)["metadata"]
    dist = meta.get("distribution") or {}
    files = meta.get("files") or []
    key = files[0]["key"] if files else "?"
    uri = files[0]["uri"] if files else "?"

    if source == "local":
        path = LOCAL[recid]
        handle = path
        size = os.path.getsize(path)
        access = "local file"
    else:
        path = uri_to_https(uri)
        handle = RangeFile(path, counter)
        size = handle.size
        access = "EOS HTTPS Range, verify=False, 不下载"

    f = uproot.open(handle)
    tree = f["Events"]
    names = list(tree.keys())
    num_entries = int(tree.num_entries)

    lines = []
    for name in names:
        b = tree[name]
        tstr = getattr(b, "typename", None) or str(getattr(b, "interpretation", "?"))
        lines.append("%-28s %-22s %s" % (name, type(b).__name__, tstr))
    with open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\data_inventory", "branches_%d.txt" % recid), "w",
              encoding="utf-8") as fh:
        fh.write("# record %d  %s\n" % (recid, path))
        fh.write("# %s\n" % access)
        fh.write("# %d branches, Events: %d entries\n" % (len(lines), num_entries))
        fh.write("\n".join(lines) + "\n")

    has_genpart = any(n.startswith("GenPart_") for n in names)
    has_genidx = "Muon_genPartIdx" in names
    genpart_names = [n for n in names if n.startswith("GenPart_")]
    muon_names = [n for n in names if n.startswith("Muon_")]

    n_read = num_entries if max_events is None else min(max_events, num_entries)
    step = 1_000_000
    acc = {"events": 0, "muons": 0, "genmatched": 0, "ev_ge2": 0,
           "gp_all": 0, "gp_mu": 0}
    pts_g, etas_g, chs_g, pts_a, etas_a = [], [], [], [], []
    base = ["Muon_pt", "Muon_eta", "Muon_charge"]
    if has_genidx:
        base.append("Muon_genPartIdx")
    exprs = base + (["nMuon"] if "nMuon" in names else [])
    # 远程只读时不做 gen 粒子级统计（GenPart_pdgId 体积大，2e6 事例会拉数 GB）；
    # 远程样本的 GenPart 存在性由 branch 清单本身证明。
    if has_genpart and source == "local":
        exprs += ["nGenPart", "GenPart_pdgId"]
    if source == "remote":
        it = tree.iterate(base, entry_start=0, entry_stop=n_read, step_size=step,
                          library="ak")
    else:
        it = uproot.iterate({handle: "Events"}, expressions=exprs,
                            entry_start=0, entry_stop=n_read, step_size=step,
                            library="ak")
    for ch in it:
        acc["events"] += len(ch["Muon_pt"])
        acc["muons"] += int(ak.sum(ch["nMuon"])) if "nMuon" in ch.fields else int(
            ak.sum(ak.num(ch["Muon_pt"])))
        if has_genidx:
            m = ch["Muon_genPartIdx"] >= 0
            acc["genmatched"] += int(ak.sum(m))
            acc["ev_ge2"] += int(ak.sum(ak.sum(m, axis=1) >= 2))
            pts_g.append(ak.to_numpy(ak.flatten(ch["Muon_pt"][m], axis=1)).astype(np.float64))
            etas_g.append(ak.to_numpy(ak.flatten(ch["Muon_eta"][m], axis=1)).astype(np.float64))
            chs_g.append(ak.to_numpy(ak.flatten(ch["Muon_charge"][m], axis=1)).astype(np.int32))
        pts_a.append(ak.to_numpy(ak.flatten(ch["Muon_pt"], axis=1)).astype(np.float64))
        etas_a.append(ak.to_numpy(ak.flatten(ch["Muon_eta"], axis=1)).astype(np.float64))
        if has_genpart and source == "local":
            acc["gp_all"] += int(ak.sum(ch["nGenPart"]))
            gp = ak.to_numpy(ak.flatten(ch["GenPart_pdgId"], axis=1))
            acc["gp_mu"] += int(np.sum(np.abs(gp) == 13))
        del ch

    pts_a = np.concatenate(pts_a) if pts_a else np.zeros(0)
    etas_a = np.concatenate(etas_a) if etas_a else np.zeros(0)
    out = {
        "record": recid,
        "title": meta.get("title"),
        "source": source,
        "access": access,
        "file_key": key,
        "file_uri": uri,
        "size_bytes": size,
        "record_distribution": dist,
        "num_entries": num_entries,
        "n_branches": len(names),
        "genpart_stats_available": has_genpart and source == "local",
        "has_GenPart": has_genpart,
        "GenPart_branches": genpart_names,
        "has_Muon_genPartIdx": has_genidx,
        "Muon_branches": muon_names,
        "has_chi2": any("chi2" in n.lower() for n in muon_names),
        "has_hits": any("hit" in n.lower() for n in muon_names),
        "isolation": [n for n in muon_names if "iso" in n.lower()],
        "id_flags": [n for n in muon_names if n.lower().endswith("id")],
        "HLT_branches": [n for n in names if n.startswith("HLT_")],
        "events_read": n_read,
        "events_total": num_entries,
        "partial": n_read < num_entries,
        "scan": acc,
        "cells_allmu": cells(pts_a, etas_a),
    }
    if has_genidx:
        pts_g = np.concatenate(pts_g) if pts_g else np.zeros(0)
        etas_g = np.concatenate(etas_g) if etas_g else np.zeros(0)
        c = cells(pts_g, etas_g)
        out["cells_genmatched"] = c
        if n_read < num_entries:
            scale = num_entries / float(n_read)
            out["cells_genmatched_extrapolated"] = {
                "scale": round(scale, 4),
                "counts": (np.array(c["counts"]) * scale).round().astype(int).tolist(),
            }
            out["scan_extrapolated"] = {
                k: round(v * scale) for k, v in acc.items() if k != "events"
            }
    if counter is not None:
        out["transferred"] = counter.as_dict()
    out["elapsed_s"] = round(time.time() - t0, 1)
    dest = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw", "D3_record%d_scan.json" % recid)
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print("[%d] %s branches=%d entries=%d read=%d gen=%s chi2=%s hits=%s %.1fs"
          % (recid, access[:18], len(names), num_entries, n_read, has_genidx,
             out["has_chi2"], out["has_hits"], out["elapsed_s"]))
    if has_genidx:
        print("      muons=%d genmatched=%d ev>=2=%d"
              % (acc["muons"], acc["genmatched"], acc["ev_ge2"]))
    if counter is not None:
        print("      transferred %s" % counter.as_dict())
    return out


def main():
    args = [int(a) for a in sys.argv[1:]]
    targets = args or (sorted(LOCAL) + REMOTE)
    for rid in targets:
        if rid in LOCAL:
            inspect(rid, "local")
        else:
            inspect(rid, "remote", max_events=REMOTE_MAX_EVENTS)


if __name__ == "__main__":
    main()
