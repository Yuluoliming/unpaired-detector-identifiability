# -*- coding: utf-8 -*-
"""D2.4：生成 data_inventory/opendata_candidates.csv。

候选 = 2012 年的模拟样本：
  A. `listing_cms_datasets_2012.json` 里 type.secondary=[Simulated] 的 378 条（含 1 条 gen-sim）；
  B. 2024 年发布的 11 条约化 NanoAOD（`nanoaodsim-reduced`，date_published=2019，不在 year=2012 分桶里）；
  C. 1 条 `nanoaodsim-run1`（31102，TTbar 8TeV，NanoAOD-like 格式）。

大小口径：优先用 record 的 `_file_indices`（分片文件逐个求和，取文件数最多的那个 index，
避开 merged 单文件与分片重复计数）；没有才退回 `distribution.size`。
实测教训：`files` 为空的 derived record 其 `distribution.size` 会小 1000 倍（31102）。

gen-level 列：只写本次有证据的结论，格式 `已核实（…）` / `[推断]（…）` / `否（…）`。
"""
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opendata_api import record  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw")
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\data_inventory", "opendata_candidates.csv")

# 本次实测过 branch 的 record（见 data_inventory/branches_<id>.txt 与 raw/D3_record<id>_scan.json）
LOCAL_SCANNED = {12351, 12352, 12353, 12361, 12362, 12363, 12364}
REMOTE_SCANNED = {12354, 12355, 12356, 12357, 31102}
NO_GEN = {12361, 12362, 12363, 12364}

PHYS = re.compile(r"(M-?\d+[pT]?\w*|PtZ-?\d+\w*|HT-?\d+\w*|mll\d+|mZZ\d+-\d+|pT-?\d+|"
                  r"MuPt\d+|Mass-?\d+|Pt-\d+To\d+)", re.I)
ENERGY = re.compile(r"(\d+TeV)")
TUNE = re.compile(r"(Tune\d\w*|TuneZ2star|TuneZ2Star|Tune4C|TuneCUETP8M1)", re.I)


def true_size(meta):
    """返回 (bytes, files, 来源说明)。

    坑（本次实测）：
      1. _file_indices 可能是**多个分片索引**，必须全部求和（7866 = 3 + 14 = 17 个文件）。
      2. derived record 的 distribution.size 可能小 1000 倍（31102 报 31 MB，实际 31.7 GB）。
      3. 31102 另有 1 个 merged 单文件索引，与分片内容重复，求和会翻倍，需按「单文件且大小≈其余之和」剔除。
    """
    dist = meta.get("distribution") or {}
    dsize = dist.get("size")
    dn = dist.get("number_files")
    idx = meta.get("_file_indices") or []
    sums = []
    n_all = 0
    size_all = 0
    for it in idx:
        fs = it.get("files") or []
        n_all += len(fs)
        s_ = sum(f.get("size") or 0 for f in fs)
        size_all += s_
        sums.append((len(fs), s_))
    note = "_file_indices[%d indices, %d files]" % (len(idx), n_all)
    # 剔除 merged 重复索引
    merged_dropped = False
    if len(sums) > 1:
        for i, (n, s_) in enumerate(sums):
            if n == 1 and size_all - s_ > 0 and abs(s_ - (size_all - s_)) < 0.02 * (size_all - s_):
                note += "; 剔除 merged 单文件索引 %d" % i
                size_all -= s_
                n_all -= n
                merged_dropped = True
                break
    # merged 索引被剔除后，剩下一整套分片；此时 distribution.size 若小一个量级以上，
    # 说明它记的是 merged 单文件的元数据（31102 实测小 1000 倍），必须以分片求和为准。
    if merged_dropped and dsize and size_all > 10 * dsize:
        return size_all, n_all, note + ("; distribution.size=%d 偏小 %.0f 倍（该字段记的是 KiB），以分片求和为准" % (dsize, size_all / dsize))
    if dsize and n_all and abs(size_all - dsize) <= 0.01 * max(dsize, 1):
        return size_all, n_all, note + "; 与 distribution.size 一致"
    if n_all and n_all == dn:
        return size_all, n_all, note + ("; distribution.size=%d 与分片求和不符" % dsize if dsize else "")
    if dsize:
        return dsize, dn, "distribution.size" + (" ; _file_indices 只列了 %d/%s 个文件，未采用" % (n_all, dn) if n_all != dn else "")
    return (size_all or None), (n_all or dn), note


def gen_evidence(recid, meta):
    has_sem = bool(meta.get("dataset_semantics"))
    if recid in NO_GEN:
        return "否（本次实测该文件 32 个 branch，无 GenPart_* 也无 Muon_genPartIdx）"
    if recid in LOCAL_SCANNED:
        return ("已核实（本次实测文件 branch 含 Muon_genPartIdx 与 GenPart_*，"
                "见 branches_%d.txt）" % recid)
    if recid in REMOTE_SCANNED:
        return ("已核实（经 EOS HTTP Range 只读打开，branch 清单含 Muon_genPartIdx 与 GenPart_*，"
                "未下载整文件，见 branches_%d.txt）" % recid)
    if meta.get("dataset_semantics_files") or has_sem:
        return "已核实（元数据：record 的 dataset_semantics 列出 GenPart_*，本次未开文件）"
    fmt = " ".join((meta.get("distribution") or {}).get("formats") or [])
    if "aodsim" in fmt or "gen-sim" in fmt:
        return ("[推断]（AODSIM/GEN-SIM 格式按定义含 gen 粒子集合；本次未下载 AODSIM 验证；"
                "该 record 无 dataset_semantics 字段）")
    return "[推断]（无直接证据）"


def kind(meta):
    """任务书要求二选一（Collision / Simulated）；Derived record 按其格式归派。"""
    sec = (meta.get("type") or {}).get("secondary") or []
    f = (meta.get("distribution") or {}).get("formats") or []
    if "Simulated" in sec or any("nanoaodsim" in x for x in f):
        return "Simulated"
    if "Collision" in sec or any(x.startswith("nanoaod-") for x in f):
        return "Collision"
    return ",".join(sec)


def fmt_label(meta):
    f = (meta.get("distribution") or {}).get("formats") or []
    if "nanoaodsim-reduced" in f:
        return "约化 NanoAOD"
    if "nanoaodsim-run1" in f:
        return "NanoAOD-like Run1"
    if "aodsim" in f:
        return "AODSIM"
    if "gen-sim" in f:
        return "GEN-SIM"
    return "+".join(f)


def row_from(recid, meta, rawfile, year_hint):
    title = meta.get("title") or ""
    parts = title.split("/")
    name = parts[1] if len(parts) > 2 else title
    energ = ENERGY.search(name)
    gen_tag = ""
    if energ:
        tail = name[energ.end():].lstrip("-_")
        gen_tag = tail
    phys = sorted(set(m.group(0) for m in PHYS.finditer(name)))
    tune = sorted(set(TUNE.findall(name)))
    sd = meta.get("system_details") or {}
    gt = sd.get("global_tag") or ""
    rel = sd.get("release") or ""
    comb = "; ".join(x for x in [rel, gt] if x)
    size_bytes, nfiles, sizenote = true_size(meta)
    dist = meta.get("distribution") or {}
    nev = dist.get("number_events")
    year = year_hint
    ci = meta.get("collision_information") or {}
    rp = meta.get("run_period") or []
    if rp:
        m = re.search(r"Run(\d{4})", rp[0])
        if m:
            year = m.group(1)
    return {
        "record": recid,
        "标题": title,
        "年份": year,
        "类型": kind(meta),
        "格式": fmt_label(meta),
        "事例数": nev,
        "总大小_GB": None if not size_bytes else round(size_bytes / 1e9, 3),
        "文件数": nfiles,
        "大小与文件数来源": sizenote,
        "dataset_name": name,
        "生成器": gen_tag,
        "tune": ";".join(tune),
        "标题中的相空间限定": " | ".join(phys),
        "global_tag_或_CMSSW": comb,
        "collision_energy": ci.get("energy") or "",
        "run_period": ",".join(rp),
        "date_published": meta.get("date_published"),
        "是否有gen-level信息": gen_evidence(recid, meta),
        "原始JSON": rawfile,
    }


def main():
    rows = []
    listing = json.load(open(os.path.join(RAW, "listing_cms_datasets_2012.json"), encoding="utf-8"))
    n_sim = 0
    for h in listing:
        meta = h["metadata"]
        if "Simulated" not in ((meta.get("type") or {}).get("secondary") or []):
            continue
        n_sim += 1
        rows.append(row_from(h["id"], meta, "listing_cms_datasets_2012.json", "2012"))
    print("2012 listing 里的 Simulated:", n_sim)

    extra = sorted(set([12351, 12352, 12353, 12354, 12355, 12356, 12357,
                        12361, 12362, 12363, 12364, 31102]))
    for recid in extra:
        path = os.path.join(RAW, "record_%d.json" % recid)
        if os.path.exists(path):
            meta = json.load(open(path, encoding="utf-8"))["metadata"]
        else:
            meta = record(recid)["metadata"]
        rows.append(row_from(recid, meta, "record_%d.json" % recid, "2012"))

    rows.sort(key=lambda r: (r["格式"] != "约化 NanoAOD", r["格式"] != "NanoAOD-like Run1",
                             -(r["事例数"] or 0)))
    cols = list(rows[0].keys())
    with open(OUT, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("rows", len(rows), "->", OUT)
    from collections import Counter
    print(Counter((r["格式"], r["类型"]) for r in rows))


if __name__ == "__main__":
    main()
