"""D6 report numbers: aggregates over data_inventory/opendata_candidates.csv.

Nothing here is new evidence: every number is a sum/count over the CSV columns,
and the CSV row points at the raw API JSON.  Saving the aggregates keeps the
report traceable to a file.

Outputs: data_inventory/raw/D6_report_numbers.json
Run:     py -3.10 code/d6_report_numbers.py
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAND = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\data_inventory", "opendata_candidates.csv")
OUT = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw", "D6_report_numbers.json")


def main():
    rows = list(csv.DictReader(open(CAND, encoding="utf-8-sig")))

    def num(r, key, cast=float):
        v = (r.get(key) or "").strip()
        try:
            return cast(float(v))
        except Exception:
            return 0

    by_fmt = {}
    for r in rows:
        b = by_fmt.setdefault(r["格式"], {"n": 0, "events": 0, "bytes": 0.0, "gen_verified": 0})
        b["n"] += 1
        b["events"] += num(r, "事例数", int)
        b["bytes"] += num(r, "总大小_GB") * 1e9
        if r["是否有gen-level信息"].startswith("已核实"):
            b["gen_verified"] += 1

    reduced = [r for r in rows if r["格式"] == "约化 NanoAOD"]
    run1 = [r for r in rows if r["格式"] == "NanoAOD-like Run1"]
    aod = [r for r in rows if r["格式"] == "AODSIM"]

    out = {
        "source_csv": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/data_inventory/opendata_candidates.csv",
        "n_rows": len(rows),
        "by_format": by_fmt,
        "reduced_nanoaod": [
            {"record": r["record"], "events": num(r, "事例数", int), "gb": num(r, "总大小_GB"),
             "gen": r["是否有gen-level信息"][:60], "title": r["标题"]} for r in reduced
        ],
        "run1_nanoaod_like": [
            {"record": r["record"], "events": num(r, "事例数", int), "gb": num(r, "总大小_GB"),
             "files": r["文件数"], "title": r["标题"], "size_note": r["大小与文件数来源"]} for r in run1
        ],
        "aodsim_low_mass_dy": [
            {"record": r["record"], "events": num(r, "事例数", int), "gb": num(r, "总大小_GB"),
             "files": r["文件数"], "title": r["标题"]} for r in aod
            if "DYToMuMu" in r["标题"] or "M-6To15" in r["标题"] or "M-15To50" in r["标题"]
        ],
        "aodsim_top_by_events": [
            {"record": r["record"], "events": num(r, "事例数", int), "gb": num(r, "总大小_GB"),
             "title": r["标题"][:110]} for r in
            sorted(aod, key=lambda r: -num(r, "事例数", int))[:10]
        ],
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", OUT)
    for k, v in by_fmt.items():
        print(" %-18s n=%-4d events=%-11d %10.1f GB  gen已核实=%d"
              % (k, v["n"], v["events"], v["bytes"] / 1e9, v["gen_verified"]))


if __name__ == "__main__":
    main()
