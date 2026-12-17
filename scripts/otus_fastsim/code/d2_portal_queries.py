"""D2: query CERN Open Data portal and persist every raw API response.

Every network call is throttled to >=1.1 s (task rule D2.1) and every response
body is written verbatim to data_inventory/raw/ by opendata_api.fetch(). A query
log is written to data_inventory/raw/D2_query_log.json so that the final report
can cite, for each number, the exact raw file it came from.

Facet semantics established by probing (see raw/search_probe_*.json):
  * experiment=CMS                -- CMS only
  * type=Dataset                  -- primary record type only (66 074 records)
  * year=<a>--<b>                 -- range facet, both ends inclusive, values are
                                     data-taking years, not publication years
                                     (year=2012--2012 -> 7322; 2013--2013 -> 458;
                                     2012--2013 -> 7780)
  * file_type=nanoaodsim-reduced  -- reduced NanoAOD simulated samples (11 total)
  * q supports a trailing '*' wildcard; a bare token is matched literally, which
    is why q=DYJetsToLL returns 1 hit but q=DYJetsToLL* returns 188.

Usage:  py -3.10 code/d2_portal_queries.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opendata_api as api  # noqa: E402

RAW = api.RAW

KEYWORDS = [
    "DYJetsToLL", "DYToMuMu", "DYToLL", "JPsi", "Jpsi", "JpsiToMuMu",
    "Upsilon", "Psi2S", "BuToJpsiK", "Onia", "MuMu",
    "reduced NanoAOD", "NanoAOD", "DoubleMuParked", "SingleMu",
]

PAGINATE_CAP = 300  # do not walk more than this many records per keyword query


def paginate(params: dict, tag: str, max_pages: int = 20) -> tuple[list[dict], int]:
    hits: list[dict] = []
    page = 1
    total = 0
    while page <= max_pages:
        p = dict(params)
        p["size"] = 100
        p["page"] = page
        d = api.search(p, f"{tag}_p{page}")
        total = d["hits"]["total"]
        batch = d["hits"]["hits"]
        hits.extend(batch)
        if not batch or len(hits) >= total:
            break
        page += 1
    return hits, total


def main() -> None:
    log: dict = {"keyword_queries": [], "year_listings": [], "other": []}

    # ---- D2.2 keyword queries, restricted to CMS -------------------------
    for kw in KEYWORDS:
        tag = kw.replace(" ", "_")
        d = api.search({"q": kw, "experiment": "CMS", "size": 1}, f"kw_{tag}_count")
        n = d["hits"]["total"]
        entry = {"query": kw, "n_hits_CMS": n, "q_used": kw, "pages_walked": 0}
        if n == 0:
            d2 = api.search({"q": kw + "*", "experiment": "CMS", "size": 1},
                            f"kw_{tag}_wildcard_count")
            entry["wildcard_fallback"] = {"q": kw + "*",
                                          "n_hits_CMS": d2["hits"]["total"]}
            if d2["hits"]["total"] > 0:
                d = d2
                n = d2["hits"]["total"]
                entry["q_used"] = kw + "*"
        if 0 < n <= PAGINATE_CAP:
            hits, total = paginate({"q": entry["q_used"], "experiment": "CMS"},
                                   f"kw_{tag}")
            entry["pages_walked"] = (len(hits) + 99) // 100
            entry["used_exact_query"] = True
        else:
            hits = d["hits"]["hits"][:1]
            total = n
            entry["used_exact_query"] = False
        entry["n_hits_final"] = len(hits) if entry["used_exact_query"] else n
        entry["recids"] = [h["id"] for h in hits]
        log["keyword_queries"].append(entry)
        print(f"kw {kw:20s} n={n:6d} walked={len(hits):5d}", flush=True)

    # ---- D2.2/D2.3 year listings ----------------------------------------
    for year in (2011, 2012):
        hits, total = paginate({"experiment": "CMS", "year": f"{year}--{year}",
                                "type": "Dataset"}, f"cms_datasets_{year}")
        sec = [h["metadata"].get("type", {}) for h in hits]
        log["year_listings"].append({
            "year": year,
            "n_records": total,
            "n_walked": len(hits),
            "n_simulated": sum(1 for s in sec
                               if "Simulated" in (s.get("secondary") or [])),
            "n_nanoaodsim_reduced": sum(
                1 for h in hits
                if "nanoaodsim-reduced" in ((h["metadata"].get("distribution") or {})
                                            .get("formats") or [])),
        })
        with open(os.path.join(RAW, f"listing_cms_datasets_{year}.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(hits, fh, ensure_ascii=False)
        print(f"year {year}: {len(hits)}/{total} CMS Dataset records", flush=True)

    # 2015 and 2016 have 7 235 / 43 244 CMS Dataset records: full pagination is
    # out of scope (D2.3 asks only for record numbers and titles of the muon-pair
    # and NanoAOD samples). Query them directly.
    for year in (2015, 2016):
        rec: dict = {"year": year, "queries": []}
        for kw in ("DYJetsToLL*", "Jpsi*", "Upsilon*", "Psi2S*", "MuMu*",
                   "reduced NanoAOD"):
            d = api.search({"q": kw, "experiment": "CMS",
                            "year": f"{year}--{year}", "type": "Dataset",
                            "size": 100}, f"year_{year}_{kw.replace(' ', '_').replace('*', 'star')}")
            hl = d["hits"]["hits"]
            rec["queries"].append({
                "q": kw, "n_hits": d["hits"]["total"],
                "recids": [h["id"] for h in hl],
                "titles": {str(h["id"]): h["metadata"].get("title") for h in hl},
            })
            print(f"year {year} q={kw:16s} n={d['hits']['total']:5d}", flush=True)
        d = api.search({"experiment": "CMS", "year": f"{year}--{year}",
                        "type": "Dataset", "file_type": "nanoaodsim-reduced",
                        "size": 100},
                       f"year_{year}_filetype_nanoaodsim_reduced")
        rec["nanoaodsim_reduced_total"] = d["hits"]["total"]
        log["year_listings"].append(rec)

    # ---- D2.1 explicit reduced-NanoAOD simulated universe ----------------
    hits, total = paginate({"file_type": "nanoaodsim-reduced", "type": "Dataset"},
                           "filetype_nanoaodsim_reduced")
    log["other"].append({"query": "file_type=nanoaodsim-reduced",
                         "n_hits": total, "recids": [h["id"] for h in hits]})
    with open(os.path.join(RAW, "listing_filetype_nanoaodsim_reduced.json"), "w",
              encoding="utf-8") as fh:
        json.dump(hits, fh, ensure_ascii=False)
    print(f"file_type=nanoaodsim-reduced: {len(hits)}/{total}", flush=True)

    with open(os.path.join(RAW, "D2_query_log.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, ensure_ascii=False, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
