# -*- coding: utf-8 -*-
"""T2b API helpers: reuse lit_api pacing/caching, redirect raw output to lit/raw/t2b/."""
import json
import os
import sys
import time
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import lit_api  # noqa: E402

T2B = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw", "t2b")
os.makedirs(T2B, exist_ok=True)
lit_api.RAW = T2B
lit_api.MIN_GAP["crossref"] = 1.3
lit_api._last["crossref"] = 0.0

QFILE = os.path.join(T2B, "queries.json")
_records = []
if os.path.exists(QFILE):
    with open(QFILE, encoding="utf-8") as f:
        _records = json.load(f)


def _write_queries():
    with open(QFILE, "w", encoding="utf-8") as f:
        json.dump(_records, f, ensure_ascii=False, indent=1)


def log_query(record):
    key = (record.get("kind"), record.get("query"), record.get("raw"))
    for r in _records:
        if (r.get("kind"), r.get("query"), r.get("raw")) == key:
            return
    _records.append(record)
    _write_queries()


lit_api.log_query = log_query


def save(name, obj):
    path = os.path.join(T2B, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    return path


def crossref(query, rows=5, tag="q"):
    params = {"query.bibliographic": query, "rows": rows}
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    data, cached = lit_api.fetch(url, "crossref", "cr_" + tag + ".json")
    parsed = json.loads(data.decode("utf-8"))
    items = parsed.get("message", {}).get("items", [])
    log_query({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "crossref",
               "query": query, "returned": len(items), "raw": "cr_" + tag + ".json",
               "cached": cached, "url": url})
    return parsed


def crossref_norm(it):
    authors = []
    for a in it.get("author", []) or []:
        nm = (a.get("given", "") + " " + a.get("family", "")).strip() or a.get("name", "")
        if nm:
            authors.append(nm)
    year = None
    for k in ("published-print", "published-online", "issued", "created"):
        parts = (it.get(k) or {}).get("date-parts")
        if parts and parts[0] and parts[0][0]:
            year = parts[0][0]
            break
    return {"doi": it.get("DOI", ""), "title": " ".join((it.get("title") or [""])[0].split()),
            "authors": authors, "year": year,
            "container": (it.get("container-title") or [""])[0],
            "volume": it.get("volume", ""), "page": it.get("page", ""),
            "type": it.get("type", ""), "publisher": it.get("publisher", "")}


def inspire_hits(raw):
    return raw.get("hits", {}).get("hits", [])
