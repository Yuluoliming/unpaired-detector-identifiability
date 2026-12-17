"""D3.4 evidence collection: AOD/AODSIM processing route.

Collects (a) record metadata for the CMS Open Data VM / container / Run1 NanoAOD-like
tool, and (b) the official documentation pages that state the required CMSSW release,
the environment name and the resource cost.  Everything is saved verbatim under
data_inventory/raw/ so the report can cite file + field.

Run:  py -3.10 code\d34_collect.py
"""
import json
import os
import re
import sys
import time

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import opendata_api  # noqa: E402

RAW = os.path.join("data_inventory", "raw")
RECORDS = [252, 12505, 12340]
DOC_PAGES = [
    "cms-getting-started-2011",
    "cms-getting-started-aod",
    "cms-virtual-machine-2011",
    "cms-open-data-container",
    "cms-guide-for-condition-database",
]
KEYWORDS = re.compile(r"(\bGB\b|\bMB\b|\bTB\b|disk|memory|RAM|minutes|hours|cmsrel|container image|docker|slc6|CMSSW_5_3)", re.I)


def fetch_doc(name):
    url = "https://opendata.cern.ch/docs/" + name
    try:
        r = requests.get(url, timeout=60)
    except Exception as exc:  # noqa: BLE001
        return {"page": name, "url": url, "status": None, "error": repr(exc)}
    out = {"page": name, "url": url, "status": r.status_code, "bytes": len(r.content)}
    if r.status_code == 200:
        path = os.path.join(RAW, "docs_%s.html" % name.replace("-", "_"))
        with open(path, "wb") as fh:
            fh.write(r.content)
        out["saved"] = path
        text = re.sub(r"<script.*?</script>|<style.*?</style>", " ", r.text, flags=re.S | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"&[a-z]+;", " ", text)
        text = re.sub(r"\s+", " ", text)
        hits = []
        for m in KEYWORDS.finditer(text):
            a = max(0, m.start() - 160)
            b = min(len(text), m.end() + 160)
            hits.append(text[a:b].strip())
        # de-duplicate overlapping windows
        out["hits"] = hits[:40]
        with open(os.path.join(RAW, "docs_%s_text.txt" % name.replace("-", "_")), "w", encoding="utf-8") as fh:
            fh.write(text)
    return out


def main():
    log = {"records": [], "docs": []}
    for rec in RECORDS:
        try:
            meta = opendata_api.record(rec)
            log["records"].append({
                "record": rec,
                "title": (meta.get("metadata") or {}).get("title"),
                "raw": os.path.join(RAW, "record_%d.json" % rec),
            })
        except Exception as exc:  # noqa: BLE001
            log["records"].append({"record": rec, "error": repr(exc)})
    for page in DOC_PAGES:
        time.sleep(1.1)
        log["docs"].append(fetch_doc(page))
    with open(os.path.join(RAW, "D3_4_doc_collection.json"), "w", encoding="utf-8") as fh:
        json.dump(log, fh, ensure_ascii=False, indent=1)
    for d in log["docs"]:
        print("[doc] %-32s status=%s bytes=%s saved=%s" % (d["page"], d.get("status"), d.get("bytes"), d.get("saved")))
    for r in log["records"]:
        print("[rec] %-6s %s" % (r["record"], r.get("title") or r.get("error")))


if __name__ == "__main__":
    main()
