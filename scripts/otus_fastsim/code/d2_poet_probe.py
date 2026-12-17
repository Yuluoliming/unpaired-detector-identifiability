"""D2 probe: file_type facets that the first pass missed.

The 2015 keyword searches returned records whose `distribution.formats` contain
`nanoaodsim-poet` / `nanoaod-poet`, i.e. reduced NanoAOD produced with the POET
tool for 2015 data.  The first file_type pass only counted nanoaodsim,
nanoaodsim-run1, nanoaodsim-reduced, nanoaod-run1 and nanoaod-reduced, so this
script fills the gap.

Writes one raw JSON per query plus data_inventory/raw/D2_poet_counts.json.
Run:  py -3.10 code\\d2_poet_probe.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.join("code"))
import opendata_api as api  # noqa: E402

RAW = os.path.join("data_inventory", "raw")
YEARS = ["2010", "2011", "2012", "2015", "2016"]
FTS = ["nanoaodsim-poet", "nanoaod-poet"]


def search(tag, **params):
    params.setdefault("size", 1)
    return api.search(params, tag)


def total_of(res):
    return ((res.get("hits") or {}).get("total")) if isinstance(res, dict) else None


def main():
    out = {"method": "GET https://opendata.cern.ch/api/records/?experiment=CMS&size=1&q=", "results": {}}
    for ft in FTS:
        tag = "ft_%s" % ft
        res = search(tag, file_type=ft)
        out["results"][ft] = {"total_all_years": total_of(res), "file": "raw/%s.json" % tag}
        print(ft, "all years:", total_of(res))
        for year in YEARS:
            tag = "ft_%s_%s" % (ft, year)
            res = search(tag, file_type=ft, year="%s--%s" % (year, year))
            out["results"][ft].setdefault("by_year", {})[year] = total_of(res)
            print("  ", ft, year, total_of(res))
    with open(os.path.join(RAW, "D2_poet_counts.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote data_inventory/raw/D2_poet_counts.json")


if __name__ == "__main__":
    main()
