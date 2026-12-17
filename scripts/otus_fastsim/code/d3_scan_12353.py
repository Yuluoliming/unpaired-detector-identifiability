# -*- coding: utf-8 -*-
"""D3.2/D3.3 + D4 对 record 12353 的本地原始约化 NanoAOD 文件做实测。

输入：D:\\cms_opendata\\12353\\DYJetsToLL.root（D1 盘点发现本机已有副本，
      大小 9,247,252,629 B、adler32:dfd0d57c，与 record 12353 元数据一致）
输出：
  data_inventory/branches_12353.txt        全部 branch 与类型
  data_inventory/raw/D3_record12353_scan.json  三个问题的答案 + 计数
"""
import json
import os
import sys
import time

import awkward as ak
import numpy as np
import uproot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = r"D:\cms_opendata\12353\DYJetsToLL.root"
RECORD = 12353

ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
PT_EDGES = [3.5, 5.0, 8.0, 15.0, 40.0, 200.0]


def counts_2d(pt, eta, mask=None):
    """按 D4 网格计数，返回 4x5 int 矩阵与上/下溢。"""
    if mask is not None:
        pt = pt[mask]
        eta = eta[mask]
    abseta = np.abs(np.asarray(eta, dtype=np.float64))
    pt = np.asarray(pt, dtype=np.float64)
    in_eta = (abseta >= ETA_EDGES[0]) & (abseta < ETA_EDGES[-1])
    in_pt = (pt >= PT_EDGES[0]) & (pt < PT_EDGES[-1])
    hist, _, _ = np.histogram2d(
        abseta[in_eta & in_pt], pt[in_eta & in_pt],
        bins=[ETA_EDGES, PT_EDGES],
    )
    out = {
        "counts": hist.astype(int).tolist(),
        "eta_edges": ETA_EDGES,
        "pt_edges": PT_EDGES,
        "n_in_grid": int(hist.sum()),
        "underflow_pt": int((pt < PT_EDGES[0]).sum()),
        "overflow_pt": int((pt >= PT_EDGES[-1]).sum()),
        "abseta_overflow": int((abseta >= ETA_EDGES[-1]).sum()),
        "n_outside_abseta": int((~in_eta).sum()),
    }
    if len(pt):
        out["pt_range"] = [float(np.min(pt)), float(np.max(pt))]
        out["abseta_range"] = [float(np.min(abseta)), float(np.max(abseta))]
        out["pt_quantiles"] = {
            q: float(np.quantile(pt, q)) for q in (0.01, 0.5, 0.99, 0.999)
        }
        out["abseta_quantiles"] = {
            q: float(np.quantile(abseta, q)) for q in (0.01, 0.5, 0.99, 0.999)
        }
    return out


def main():
    t0 = time.time()
    out = {"record": RECORD, "path": PATH, "size_bytes": os.path.getsize(PATH)}

    f = uproot.open(PATH)
    out["keys"] = list(f.keys())
    tree = f["Events"]
    out["num_entries"] = int(tree.num_entries)

    lines = []
    for name in tree.keys():
        b = tree[name]
        cls = type(b).__name__
        tstr = getattr(b, "typename", None) or str(getattr(b, "interpretation", "?"))
        lines.append("%-28s %-22s %s" % (name, cls, tstr))
    out["n_branches"] = len(lines)
    with open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\data_inventory", "branches_12353.txt"), "w",
              encoding="utf-8") as fh:
        fh.write("# record %d  %s\n" % (RECORD, PATH))
        fh.write("# %d branches, Events: %d entries\n" % (len(lines), tree.num_entries))
        fh.write("\n".join(lines) + "\n")

    names = set(tree.keys())

    # ---- 问题 1：gen 字段 ----
    q1 = {
        "GenPart_branches": sorted(n for n in names if n.startswith("GenPart_")),
        "muon_genmatch_branches": sorted(n for n in names if "genPartIdx" in n or "genPart" in n.lower()),
    }
    # ---- 问题 2：reco μ 上的 χ²/击中数/isolation/ID ----
    mu = sorted(n for n in names if n.startswith("Muon_"))
    q2 = {
        "Muon_branches": mu,
        "has_chi2": any("chi2" in n.lower() for n in mu),
        "has_hits": any(("nhits" in n.lower()) or ("hit" in n.lower()) for n in mu),
        "has_isolation": [n for n in mu if "iso" in n.lower()],
        "has_id_flag": [n for n in mu if n.lower().endswith("id") or "tight" in n.lower() or "soft" in n.lower()],
        "note": "按 branch 名做字面检查；χ² 与径迹击中数是 AOD 层 muon 对象的量，"
                "约化 NanoAOD 的 Muon_* 集合里没有同名 branch。",
    }
    out["Q1_gen_fields"] = q1
    out["Q2_reco_muon_fields"] = q2

    # ---- 问题 3 + D4：逐块扫描 ----
    tot_ev = 0
    n_mu = 0
    n_mu_gen = 0
    ev_ge2_gen = 0
    pt_g, eta_g, ch_g = [], [], []
    pt_all, eta_all = [], []
    n_genpart_mu = 0
    n_genpart = 0
    step = 2_000_000
    for chunk in uproot.iterate(
        {PATH: "Events"},
        expressions=[
            "nMuon", "Muon_pt", "Muon_eta", "Muon_charge", "Muon_genPartIdx",
            "Muon_softId", "Muon_tightId",
            "nGenPart", "GenPart_pdgId",
        ],
        step_size=step,
        library="ak",
    ):
        ne = len(chunk["nMuon"])
        tot_ev += ne
        gidx = chunk["Muon_genPartIdx"]
        m = gidx >= 0
        n_mu += int(ak.sum(chunk["nMuon"]))
        n_mu_gen += int(ak.sum(m))
        pt_g.append(ak.to_numpy(ak.flatten(chunk["Muon_pt"][m], axis=1)).astype(np.float64))
        eta_g.append(ak.to_numpy(ak.flatten(chunk["Muon_eta"][m], axis=1)).astype(np.float64))
        ch_g.append(ak.to_numpy(ak.flatten(chunk["Muon_charge"][m], axis=1)).astype(np.int32))
        pt_all.append(ak.to_numpy(ak.flatten(chunk["Muon_pt"], axis=1)).astype(np.float64))
        eta_all.append(ak.to_numpy(ak.flatten(chunk["Muon_eta"], axis=1)).astype(np.float64))
        n_gen = ak.sum(m, axis=1)
        ev_ge2_gen += int(ak.sum(n_gen >= 2))
        gp = chunk["GenPart_pdgId"]
        n_genpart += int(ak.sum(chunk["nGenPart"]))
        n_genpart_mu += int(ak.sum(np.abs(ak.to_numpy(ak.flatten(gp, axis=1))) == 13))
        del gp, gidx, m
    pt_g = np.concatenate(pt_g) if pt_g else np.zeros(0)
    eta_g = np.concatenate(eta_g) if eta_g else np.zeros(0)
    ch_g = np.concatenate(ch_g) if ch_g else np.zeros(0)
    pt_all = np.concatenate(pt_all) if pt_all else np.zeros(0)
    eta_all = np.concatenate(eta_all) if eta_all else np.zeros(0)

    out["scan"] = {
        "n_events": tot_ev,
        "n_muon_all": n_mu,
        "n_muon_genmatched": n_mu_gen,
        "frac_muon_genmatched": round(n_mu_gen / n_mu, 6) if n_mu else None,
        "n_events_ge2_genmatched": ev_ge2_gen,
        "n_genpart_all": n_genpart,
        "n_genpart_muon_pdgId13": n_genpart_mu,
        "n_muon_genmatched_pos": int((ch_g > 0).sum()),
        "n_muon_genmatched_neg": int((ch_g < 0).sum()),
    }
    out["cells_genmatched"] = counts_2d(pt_g, eta_g)
    out["cells_allmu"] = counts_2d(pt_all, eta_all)

    # 每格至少 1e4
    c = np.array(out["cells_genmatched"]["counts"])
    out["cells_genmatched"]["cells_ge_1e4"] = int((c >= 10000).sum())
    out["cells_genmatched"]["cells_gt_0"] = int((c > 0).sum())

    out["elapsed_s"] = round(time.time() - t0, 1)
    dest = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw", "D3_record12353_scan.json")
    with open(dest, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    print("events", tot_ev, "muons", n_mu, "gen-matched", n_mu_gen)
    print("events with >=2 gen-matched muons:", ev_ge2_gen)
    print("grid total (gen-matched):", out["cells_genmatched"]["n_in_grid"])
    print("cells >=1e4:", out["cells_genmatched"]["cells_ge_1e4"])
    print("elapsed", out["elapsed_s"], "s ->", dest)


if __name__ == "__main__":
    main()
