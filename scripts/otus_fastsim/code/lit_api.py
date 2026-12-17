# -*- coding: utf-8 -*-
"""Shared paced HTTP client for the OTUS-FastSim T2 literature survey.

Rate limits (task book R2): arXiv >= 3 s between requests, INSPIRE >= 1 s,
at most 100 results per query.  Every request is cached on disk; every
request is appended to lit/raw/query_log.jsonl so the status file can be
reconstructed from actual runs only.
"""
import json
import os
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

RAW = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit", "raw")
OS_NS = "{http://a9.com/-/spec/opensearch/1.1/}"
ATOM = "{http://www.w3.org/2005/Atom}"
ARX = "{http://arxiv.org/schemas/atom}"

UA = "otus-fastsim-lit-survey/1.0 (academic literature survey; local run)"
MIN_GAP = {"arxiv": 3.3, "inspire": 1.3}
_last = {"arxiv": 0.0, "inspire": 0.0}


def throttle(kind):
    gap = time.time() - _last[kind]
    if gap < MIN_GAP[kind]:
        time.sleep(MIN_GAP[kind] - gap)
    _last[kind] = time.time()


def fetch(url, kind, outname, refresh=False, retries=3):
    """Return (bytes, from_cache). Saves raw response under lit/raw/<outname>."""
    os.makedirs(RAW, exist_ok=True)
    path = os.path.join(RAW, outname)
    if (not refresh) and os.path.exists(path) and os.path.getsize(path) > 0:
        with open(path, "rb") as f:
            return f.read(), True
    last_err = None
    for attempt in range(retries):
        throttle(kind)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            with open(path, "wb") as f:
                f.write(data)
            return data, False
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("fetch failed for %s: %s" % (url, last_err))


def log_query(record):
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, "query_log.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- arXiv
def arxiv_url(params):
    return "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)


def parse_arxiv(xml_bytes):
    root = ET.fromstring(xml_bytes)
    total = root.findtext(OS_NS + "totalResults", default="0")
    entries = []
    for e in root.findall(ATOM + "entry"):
        title = " ".join((e.findtext(ATOM + "title") or "").split())
        summary = " ".join((e.findtext(ATOM + "summary") or "").split())
        if title.lower() == "error":
            continue
        rid = (e.findtext(ATOM + "id") or "").strip()
        short = rid.rsplit("/abs/", 1)[-1]
        base = short.split("v")[0] if short else ""
        entries.append({
            "arxiv_id": base,
            "arxiv_versioned": short,
            "title": title,
            "abstract": summary,
            "published": (e.findtext(ATOM + "published") or "")[:10],
            "updated": (e.findtext(ATOM + "updated") or "")[:10],
            "authors": [a.findtext(ATOM + "name") or "" for a in e.findall(ATOM + "author")],
            "categories": [c.get("term") for c in e.findall(ATOM + "category")],
            "primary_category": (lambda pc: (pc.get("term") if pc is not None else "") or "")(
                e.find(ARX + "primary_category")),
            "journal_ref": " ".join((e.findtext(ARX + "journal_ref") or "").split()),
            "doi": (e.findtext(ARX + "doi") or "").strip(),
            "comment": " ".join((e.findtext(ARX + "comment") or "").split()),
        })
    return {"total": int(total) if str(total).isdigit() else total, "entries": entries}


def arxiv_query(query, max_results=100, start=0, tag="q", refresh=False):
    params = {"search_query": query, "start": start,
              "max_results": max_results, "sortBy": "relevance",
              "sortOrder": "descending"}
    url = arxiv_url(params)
    safe = "arx_" + tag
    data, cached = fetch(url, "arxiv", safe + ".xml", refresh=refresh)
    parsed = parse_arxiv(data)
    log_query({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "arxiv",
               "query": query, "start": start, "max_results": max_results,
               "returned": len(parsed["entries"]), "total_available": parsed["total"],
               "raw": safe + ".xml", "cached": cached, "url": url})
    return parsed


def arxiv_by_id(id_list, tag=None, refresh=False):
    ids = id_list if isinstance(id_list, str) else ",".join(id_list)
    params = {"id_list": ids, "max_results": 100}
    url = arxiv_url(params)
    safe = "arx_id_" + (tag or ids.replace(",", "_").replace("/", "-"))
    data, cached = fetch(url, "arxiv", safe + ".xml", refresh=refresh)
    parsed = parse_arxiv(data)
    log_query({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "arxiv_id",
               "query": "id_list=" + ids, "returned": len(parsed["entries"]),
               "raw": safe + ".xml", "cached": cached, "url": url})
    return parsed


# -------------------------------------------------------------- INSPIRE
INSPIRE = "https://inspirehep.net/api/literature"


def inspire_query(q, size=25, sort="mostrecent", fields=None, tag="q", refresh=False):
    params = {"q": q, "size": size, "sort": sort, "page": 1}
    if fields:
        params["fields"] = fields
    url = INSPIRE + "?" + urllib.parse.urlencode(params)
    safe = "ins_" + tag
    data, cached = fetch(url, "inspire", safe + ".json", refresh=refresh)
    parsed = json.loads(data.decode("utf-8"))
    total = parsed.get("hits", {}).get("total", 0)
    log_query({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "inspire",
               "query": q, "size": size, "returned": len(parsed.get("hits", {}).get("hits", [])),
               "total_available": total, "raw": safe + ".json", "cached": cached, "url": url})
    return parsed


def inspire_norm(hit):
    md = hit.get("metadata", {})
    titles = md.get("titles") or []
    title = " ".join((titles[0].get("title", "") if titles else "").split())
    authors = []
    for a in (md.get("authors") or []):
        nm = a.get("full_name") or ""
        if nm:
            authors.append(nm)
    arx = ""
    for ep in (md.get("arxiv_eprints") or []):
        arx = ep.get("value", "")
        break
    dois = [d.get("value") for d in (md.get("dois") or [])]
    pub = md.get("publication_info") or []
    jr = ""
    if pub:
        p = pub[0]
        jr = " ".join(str(x) for x in [p.get("journal_title", ""), p.get("journal_volume", ""),
                                       "(%s)" % p.get("year") if p.get("year") else "",
                                       p.get("artid") or p.get("page_start") or ""] if x)
    return {
        "recid": str(hit.get("id", "")),
        "title": title,
        "authors": authors,
        "arxiv_id": arx,
        "dois": dois,
        "journal_ref": jr,
        "year": (md.get("publication_info") or [{}])[0].get("year") if pub else None,
        "citation_count": md.get("citation_count"),
        "earliest_date": md.get("earliest_date", ""),
        "abstract": "",
    }


def inspire_citations(recid, size=100, sort="mostcited", tag=None, refresh=False):
    """Papers citing recid."""
    q = "refersto:recid:%s" % recid
    return inspire_query(q, size=size, sort=sort,
                         fields="titles,authors,arxiv_eprints,publication_info,dois,citation_count,earliest_date",
                         tag=tag or ("cit_" + str(recid)), refresh=refresh)
