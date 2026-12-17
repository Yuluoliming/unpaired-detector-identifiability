"""D2 (other years): record muon-pair simulation and NanoAOD availability for
2011, 2015 and 2016.  Task book D2.3 asks only for record numbers and titles here.

Sources already on disk (this run does not query the network):
  data_inventory/raw/listing_cms_datasets_2011.json      full year listing (498 CMS Dataset records)
  data_inventory/raw/listing_cms_datasets_2012.json      full year listing (545)
  data_inventory/raw/search_year_2015_<kw>.json          2015 keyword searches
  data_inventory/raw/search_year_2016_<kw>.json          2016 keyword searches
  data_inventory/raw/search_yt_<year>_<ft>.json          year x file_type counts
  data_inventory/raw/D2_year_filetype_counts.json        count summary

Outputs:
  data_inventory/other_years.md
  data_inventory/raw/D2_other_years.json

Run:  py -3.10 code\d2_other_years.py
"""
import json
import os
import re

RAW = os.path.join("data_inventory", "raw")
OUT_MD = os.path.join("data_inventory", "other_years.md")
OUT_JSON = os.path.join(RAW, "D2_other_years.json")

CATS = [
    ("DYJetsToLL", re.compile(r"DYJetsToLL", re.I)),
    ("DYToMuMu", re.compile(r"DYToMuMu", re.I)),
    ("Jpsi", re.compile(r"J/?psi", re.I)),
    ("Upsilon", re.compile(r"Upsilon", re.I)),
    ("Psi2S", re.compile(r"Psi2S|Psi\(2S\)", re.I)),
    ("Onia", re.compile(r"Onia", re.I)),
    ("MuMu(任意)", re.compile(r"MuMu", re.I)),
]
KW2015 = ["DYJetsToLLstar", "Jpsistar", "Upsilonstar", "Psi2Sstar", "MuMustar", "reduced_NanoAOD"]


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def hits_of(obj):
    # 全量 listing 落盘时是一个 hit 列表；单次查询落盘时是 {aggregations, hits, links}
    if isinstance(obj, list):
        return obj
    return ((obj.get("hits") or {}).get("hits") or []) if isinstance(obj, dict) else []


def total_of(obj):
    return ((obj.get("hits") or {}).get("total")) if isinstance(obj, dict) else None


def meta(h):
    return h.get("metadata") or {}


def formats(h):
    return ",".join((meta(h).get("distribution") or {}).get("formats") or [])


def scan_listing(path, year):
    """Count categories and collect up to 3 examples each from a full year listing."""
    data = load(path)
    hits = hits_of(data)
    out = {"year": year, "listing_file": os.path.relpath(path).replace("\\", "/"),
           "n_records": len(hits), "n_simulated": 0, "categories": {}}
    by_fmt = {}
    for cat, pat in CATS:
        out["categories"][cat] = {"n": 0, "examples": []}
    for h in hits:
        m = meta(h)
        title = m.get("title") or ""
        secondary = (m.get("type") or {}).get("secondary") or []
        if "Simulated" in secondary:
            out["n_simulated"] += 1
        fmt = formats(h)
        by_fmt[fmt] = by_fmt.get(fmt, 0) + 1
        for cat, pat in CATS:
            if pat.search(title):
                rec = out["categories"][cat]
                rec["n"] += 1
                if len(rec["examples"]) < 3:
                    rec["examples"].append({"record": str(h.get("id")), "title": title, "formats": fmt})
    out["formats"] = dict(sorted(by_fmt.items(), key=lambda kv: -kv[1])[:12])
    return out


def scan_keyword_year(year):
    """2015/2016 keyword searches already on disk: totals plus up to 3 examples each."""
    out = {"year": year, "queries": {}}
    for kw in KW2015:
        path = os.path.join(RAW, "search_year_%d_%s.json" % (year, kw))
        if not os.path.exists(path):
            continue
        obj = load(path)
        hits = hits_of(obj)
        ex = []
        for h in hits[:3]:
            ex.append({"record": str(h.get("id")), "title": meta(h).get("title"),
                       "formats": formats(h)})
        sample_fmt = {}
        for h in hits:
            f = formats(h)
            sample_fmt[f] = sample_fmt.get(f, 0) + 1
        out["queries"][kw] = {
            "file": os.path.relpath(path).replace("\\", "/"),
            "total": total_of(obj),
            "returned": len(hits),
            "examples": ex,
            "formats_returned": sample_fmt,
        }
    return out


def main():
    result = {"generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/d2_other_years.py"}
    for year, fname in ((2011, "listing_cms_datasets_2011.json"), (2012, "listing_cms_datasets_2012.json")):
        result["listing_%d" % year] = scan_listing(os.path.join(RAW, fname), year)
    for year in (2015, 2016):
        result["keyword_%d" % year] = scan_keyword_year(year)
    # NanoAOD-like Run1 records for 2011/2012, from the file_type query
    nano = load(os.path.join(RAW, "search_yt_2011_nanoaodsim_run1.json"))
    result["nanoaodsim_run1_2011"] = {
        "total": total_of(nano),
        "file": "D:/otus_program_data/otus_fastsim/data_inventory/raw/search_yt_2011_nanoaodsim_run1.json",
        "examples": [{"record": str(h.get("id")), "title": meta(h).get("title")} for h in hits_of(nano)],
    }
    nano2 = load(os.path.join(RAW, "search_yt_2012_nanoaodsim_run1.json"))
    result["nanoaodsim_run1_2012"] = {
        "total": total_of(nano2),
        "file": "D:/otus_program_data/otus_fastsim/data_inventory/raw/search_yt_2012_nanoaodsim_run1.json",
        "examples": [{"record": str(h.get("id")), "title": meta(h).get("title")} for h in hits_of(nano2)],
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)

    L = []
    L.append("# 其他年份（2011 / 2015 / 2016）的 μμ 模拟与 NanoAOD 记录")
    L.append("")
    L.append("本文件只回答任务书 D2.3：2011、2015、2016 年**有没有**对应的 μμ 模拟样本和 NanoAOD 格式样本，"
             "只记 record 号与标题，不展开。所有计数来自 `data_inventory/raw/` 下已保存的 API 响应，"
             "机器可读版见 `data_inventory/raw/D2_other_years.json`。")
    L.append("")
    L.append("口径：")
    L.append("")
    L.append("- 2011/2012 用当年全量 listing（`listing_cms_datasets_<year>.json`），按标题正则分类；")
    L.append("- 2015/2016 用 `search_year_<year>_<kw>.json`（查询词带尾部 `*` 通配），只统计命中数与样例；")
    L.append("- NanoAOD 格式以门户 `file_type` facet 为准（`nanoaodsim-reduced`、`nanoaodsim-run1`、`nanoaodsim`）；")
    L.append("- 标题不含物理过程关键词的记录不计入分类命中。")
    L.append("")
    for year in (2011, 2012):
        blk = result["listing_%d" % year]
        L.append("## %d 年" % year)
        L.append("")
        L.append("来源 `%s`：CMS Dataset 记录 %d 条，其中 `type.secondary` 含 Simulated 的 %d 条。"
                 % (blk["listing_file"], blk["n_records"], blk["n_simulated"]))
        L.append("")
        L.append("| 标题类别 | 命中数 | 示例 record 与标题 |")
        L.append("|---|---|---|")
        for cat, _pat in CATS:
            rec = blk["categories"][cat]
            ex = "<br>".join("%s `%s`（formats: %s）" % (e["record"], (e["title"] or "")[:90], e["formats"] or "—")
                             for e in rec["examples"]) or "—"
            L.append("| %s | %d | %s |" % (cat, rec["n"], ex))
        L.append("")
        L.append("格式分布（前 12）：" + "；".join("%s: %d" % (k or "（空）", v) for k, v in blk["formats"].items()))
        L.append("")
    for year in (2015, 2016):
        blk = result["keyword_%d" % year]
        L.append("## %d 年" % year)
        L.append("")
        L.append("| 查询词 | 命中总数 | 返回条数 | formats（返回条目的分布） | 示例 record 与标题 |")
        L.append("|---|---|---|---|---|")
        for kw, rec in blk["queries"].items():
            fmts = "；".join("%s: %d" % (k or "（空）", v) for k, v in sorted(rec["formats_returned"].items(), key=lambda kv: -kv[1]))
            ex = "<br>".join("%s `%s`（%s）" % (e["record"], (e["title"] or "")[:90], e["formats"] or "—")
                             for e in rec["examples"]) or "—"
            L.append("| `%s*` | %s | %d | %s | %s |" % (kw.replace("star", ""), rec["total"], rec["returned"], fmts, ex))
        L.append("")
    L.append("## NanoAOD 格式的模拟样本（按年份）")
    L.append("")
    L.append("| 年份 | `nanoaodsim` | `nanoaodsim-run1` | `nanoaodsim-reduced` | `nanoaodsim-poet` | `nanoaod-poet` | 来源 |")
    L.append("|---|---|---|---|---|---|---|")
    yf = load(os.path.join(RAW, "D2_year_filetype_counts.json"))
    poet_path = os.path.join(RAW, "D2_poet_counts.json")
    poet = load(poet_path)["results"] if os.path.exists(poet_path) else {}

    def poet_count(ft, year):
        blk = poet.get(ft) or {}
        return (blk.get("by_year") or {}).get(year, "—")

    for year in ("2011", "2012", "2015", "2016"):
        row = yf.get(year) or yf.get(int(year)) or {}
        L.append("| %s | %s | %s | %s | %s | %s | `raw/D2_year_filetype_counts.json` → `%s`；POET 两列见 `raw/D2_poet_counts.json` |"
                 % (year, row.get("nanoaodsim", "—"), row.get("nanoaodsim-run1", "—"),
                    row.get("nanoaodsim-reduced", "—"), poet_count("nanoaodsim-poet", year),
                    poet_count("nanoaod-poet", year), year))
    L.append("")
    L.append("**第一轮 `file_type` 统计漏掉了 POET 两种格式**：`nanoaodsim-poet` 全库 %s 条、`nanoaod-poet` 全库 %s 条，"
             "全部属于 2015 年（`data_inventory/raw/D2_poet_counts.json`）。其中 `nanoaod-poet` 两条是碰撞数据："
             "31000 `Run2015D_SingleElectron`（14,393,070 事例）、31001 `Run2015D_SingleMuon`（22,225,949 事例）；"
             "`nanoaodsim-poet` 里与 μμ 相关的只有 4 条 DYJetsToLL_M-50 HT 分档（31005–31008，13 TeV，HT 100–200 / 200–400 / "
             "400–600 / 600–Inf），**没有 J/ψ、Υ、Ψ(2S) 的 POET 样本，也没有 DYToMuMu**（2015 年 Jpsi*/Upsilon*/MuMu* 查询返回的条目"
             "全是 MINIAODSIM）。"
             % (poet.get("nanoaodsim-poet", {}).get("total_all_years"),
                poet.get("nanoaod-poet", {}).get("total_all_years")))
    L.append("")
    L.append("`nanoaodsim-run1` 全库共 3 条：2011 年 %s 条、2012 年 %s 条。本次查询每次只取回 1 条 hit，"
             "故下面各列 1 条，完整条数见对应文件的 `hits.total`。"
             % (result["nanoaodsim_run1_2011"]["total"], result["nanoaodsim_run1_2012"]["total"]))
    L.append("")
    for key, year in (("nanoaodsim_run1_2011", 2011), ("nanoaodsim_run1_2012", 2012)):
        for e in result[key]["examples"]:
            L.append("- %d 年：%s `%s`（`%s`）" % (year, e["record"], e["title"], result[key]["file"]))
    L.append("")
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", OUT_MD, os.path.getsize(OUT_MD), "bytes")
    print("wrote", OUT_JSON, os.path.getsize(OUT_JSON), "bytes")


if __name__ == "__main__":
    main()
