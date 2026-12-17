"""D3.4 cost quantification: disk and time for the AOD/AODSIM route and for the
reduced-NanoAOD route, using only facts already on disk.

Disk facts come from the saved API responses (`data_inventory/raw/`) and
`data_inventory/opendata_candidates.csv`; time facts are the measured EOS HTTPS
throughput from `data_inventory/raw/D3_download_manifest.json`.
No network request is made and no CMSSW is installed (task rule R2).

Outputs: data_inventory/raw/D3_4_cost.json
Run:     py -3.10 code\\d34_cost.py
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw")
CAND = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\data_inventory", "opendata_candidates.csv")
OUT = os.path.join(RAW, "D3_4_cost.json")

GB = 1024.0 ** 3


def load(name):
    with open(os.path.join(RAW, name), encoding="utf-8") as fh:
        return json.load(fh)


def rows():
    with open(CAND, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    rws = rows()
    out = {"generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/d34_cost.py", "sources": {}}

    # ---- reduced NanoAOD route -------------------------------------------------
    red = []
    for r in rws:
        if r["格式"] != "约化 NanoAOD":
            continue
        red.append({
            "record": r["record"], "title": r["标题"],
            "events": int(r["事例数"]), "size_bytes": int(round(float(r["总大小_GB"]) * 1e9)),
            "size_gb": float(r["总大小_GB"]), "source_json": r["原始JSON"],
        })
    out["reduced_nanoaod"] = {
        "n_records": len(red),
        "total_bytes": sum(x["size_bytes"] for x in red),
        "total_events": sum(x["events"] for x in red),
        "records": sorted(red, key=lambda x: x["size_bytes"]),
        "note": "总大小取各 record 的 distribution.size（D3 已核对 _file_indices 一致，单文件）。",
    }

    # ---- AODSIM route ----------------------------------------------------------
    aod = [r for r in rws if r["格式"] == "AODSIM"]
    total_aod = sum(int(round(float(r["总大小_GB"]) * 1e9)) for r in aod)
    out["aodsim_2012"] = {
        "n_records": len(aod),
        "total_bytes": total_aod,
        "total_gb": total_aod / 1e9,
        "median_gb": sorted(float(r["总大小_GB"]) for r in aod)[len(aod) // 2],
        "largest": max(({"record": r["record"], "gb": float(r["总大小_GB"]), "title": r["标题"]} for r in aod),
                       key=lambda x: x["gb"]),
        "source_json": "data_inventory/opendata_candidates.csv（每行原始 record JSON 见『原始JSON』列）",
        "note": "377 条 AODSIM 全量下载的磁盘量；D4/D3 未下载任何 AODSIM。",
    }

    # low-mass DYToMuMu AODSIM: the only format in which they exist
    low = [r for r in aod if "DYToMuMu" in r["标题"]]
    out["dytomumu_aodsim"] = {
        "n_records": len(low),
        "items": [{"record": r["record"], "title": r["标题"][:150],
                   "gb": float(r["总大小_GB"]), "events": r["事例数"],
                   "files": r["文件数"]} for r in low],
        "total_gb": sum(float(r["总大小_GB"]) for r in low),
    }

    # ---- measured transfer throughput -----------------------------------------
    man = load("D3_download_manifest.json")

    def walk(obj):
        if isinstance(obj, list):
            for x in obj:
                yield from walk(x)
        elif isinstance(obj, dict):
            if "seconds" in obj and "size" in obj:
                yield obj
            else:
                for v in obj.values():
                    yield from walk(v)

    items = list(walk(man))
    tot_b = sum(float(x["size"]) for x in items)
    tot_s = sum(float(x["seconds"]) for x in items)
    out["measured_throughput"] = {
        "n_files": len(items),
        "bytes": tot_b,
        "seconds": tot_s,
        "MB_per_s": tot_b / 1e6 / tot_s,
        "per_file_MB_per_s": [{"record": x.get("record"), "MB_per_s": round(float(x["size"]) / 1e6 / float(x["seconds"]), 2)}
                              for x in items],
        "source": "D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_download_manifest.json",
        "note": "6 个约化 NanoAOD 文件的整文件下载实测；同一通道（https://opendata.cern.ch/record/<id>/files/<name>）。",
    }

    # ---- time lower bounds from that throughput -------------------------------
    bw = out["measured_throughput"]["MB_per_s"]
    out["transfer_time_lower_bound"] = {
        "basis": "按本机实测 %.2f MB/s 的 HTTP 下载速度折算，仅作传输下界；不含 CMS 软件安装、条件数据首次读取与 cmsRun 处理。" % bw,
        "tag": "[推断]",
        "reduced_65gb_hours": out["reduced_nanoaod"]["total_bytes"] / 1e6 / bw / 3600.0,
        "aodsim_2012_all_hours": total_aod / 1e6 / bw / 3600.0,
        "per_record": [{"record": x["record"], "gb": round(x["size_bytes"] / 1e9, 3),
                        "hours": round(x["size_bytes"] / 1e6 / bw / 3600.0, 2)}
                       for x in sorted(red, key=lambda y: -y["size_bytes"])],
    }

    # ---- software environment (facts from record 252 / 12505 / 12340 metadata) --
    vm = load("record_252.json")["metadata"]
    out["software_environment"] = {
        "cmssw": "CMSSW_5_3_32（2011/2012 数据与模拟，SL6/slc6）",
        "source_cmssw": "https://opendata.cern.ch/docs/cms-getting-started-2011；https://opendata.cern.ch/record/252",
        "vm_record": 252,
        "vm_image_key": "CMS-OpenData-1.5.3.ova",
        "vm_image_bytes": 20500480,
        "vm_virtual_disk_gb": 40,
        "vm_cvmfs_cache_gb": 20,
        "vm_abstract_quote": "It has a 40G virtual hard disk and a 20G cvmfs cache, which is large enough for condition data "
                             "for full event range for 2012 data",
        "container_image": "cmsopendata/cmssw_5_3_32-slc6_amd64_gcc472（system_details.container_images）",
        "nanoaod_like_tool_record": 12505,
        "nanoaod_like_tool_release": "CMSSW_4_2_8 (2010 data), CMSSW_5_3_32 (2011-2012 data)",
        "aod2nanoaod_tool_record": 12340,
        "aod2nanoaod_tool_files": [(f.get("key"), f.get("size")) for f in (load("record_12340.json")["metadata"].get("files") or [])],
        "sources": {
            "docs": ["https://opendata.cern.ch/docs/cms-getting-started-2011",
                     "https://opendata.cern.ch/docs/cms-getting-started-aod",
                     "https://opendata.cern.ch/docs/cms-virtual-machine-2011",
                     "https://opendata.cern.ch/docs/cms-guide-for-condition-database"],
            "doc_404": ["https://opendata.cern.ch/docs/cms-open-data-container"],
            "raw": ["D:/otus_program_data/otus_fastsim/data_inventory/raw/docs_cms_getting_started_2011.html",
                    "D:/otus_program_data/otus_fastsim/data_inventory/raw/docs_cms_getting_started_aod.html",
                    "D:/otus_program_data/otus_fastsim/data_inventory/raw/docs_cms_virtual_machine_2011.html",
                    "D:/otus_program_data/otus_fastsim/data_inventory/raw/docs_cms_guide_for_condition_database.html"],
        },
        "documented_time_cost_quotes": {
            "cmsrel": "cmsrel CMSSW_5_3_32 ... note that it may take a while（/docs/cms-virtual-machine-2011）",
            "conditions_first_read": "首次访问条件数据 can take very long；容器镜像内已预置 2011/2012 条件数据"
                                     "（/docs/cms-getting-started-2011）",
        },
        "throughput_documented": False,
        "throughput_note": "官方文档未给出 cmsRun 每秒事例数或单文件处理时间；本机未安装 CMSSW（R2 禁止），"
                           "故处理时间只能标 [推断] 或记为『不可得』。",
    }

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", OUT, os.path.getsize(OUT), "bytes")
    print("reduced total GB", round(out["reduced_nanoaod"]["total_bytes"] / 1e9, 3),
          "events", out["reduced_nanoaod"]["total_events"])
    print("AODSIM 2012 total GB", round(out["aodsim_2012"]["total_gb"], 2), "n", out["aodsim_2012"]["n_records"])
    print("measured MB/s", round(bw, 2))
    print("DYToMuMu AODSIM n", out["dytomumu_aodsim"]["n_records"], "total GB",
          round(out["dytomumu_aodsim"]["total_gb"], 2))


if __name__ == "__main__":
    main()
