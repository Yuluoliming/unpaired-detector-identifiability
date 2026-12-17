"""Fetch pages and verify that quotations occur verbatim in the fetched text.

Usage: python fetch_and_verify.py entries.json
entries.json: list of {"id", "url", "quote"}  (quote may be "" for a fetch-only pass).
Raw bytes go to sources_raw/<sha-of-url>.raw ; a stripped text copy to sources_raw/<id>.txt.
Raw pages already on disk are reused (no new request).  Writes sources.json.
At most one request per 3 s and 40 requests in total (counted over the cache index).
"""
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.request
import urllib.error

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "sources_raw")
INDEX = os.path.join(RAW, "_index.json")
UA = "Mozilla/5.0 (compatible; literature-check/1.0)"
MAX_REQ = 40
os.makedirs(RAW, exist_ok=True)

TRANS = {
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "−": "-", " ": " ", " ": " ", " ": " ", " ": " ",
    "­": "", "​": "", "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff",
}


def normalise(s):
    s = html.unescape(s)
    for k, v in TRANS.items():
        s = s.replace(k, v)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def strip_html(raw):
    t = raw.decode("utf-8", errors="replace")
    t = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", t)
    t = re.sub(r"(?is)<annotation[^>]*>.*?</annotation>", " ", t)  # drop TeX duplicate of MathML
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    return normalise(t)


def load_index():
    if os.path.exists(INDEX):
        with open(INDEX, encoding="utf-8") as f:
            return json.load(f)
    return {"requests": 0, "pages": {}}


def save_index(ix):
    with open(INDEX, "w", encoding="utf-8") as f:
        json.dump(ix, f, indent=1)


def fetch(url, ix):
    key = hashlib.sha256(url.encode()).hexdigest()[:16]
    path = os.path.join(RAW, key + ".raw")
    if key in ix["pages"] and os.path.exists(path):
        return path, ix["pages"][key]["status"]
    if ix["requests"] >= MAX_REQ:
        return None, "request cap reached"
    time.sleep(3.1)
    ix["requests"] += 1
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
            status = r.status
    except urllib.error.HTTPError as e:
        data, status = b"", e.code
    except Exception as e:  # network error
        data, status = b"", "error: %s" % type(e).__name__
    if status == 200 and data:
        with open(path, "wb") as f:
            f.write(data)
        ix["pages"][key] = {"url": url, "status": status}
    else:
        ix["pages"][key] = {"url": url, "status": status}
        path = None
    save_index(ix)
    return path, status


def main():
    entries = json.load(open(sys.argv[1], encoding="utf-8"))
    ix = load_index()
    out = []
    for e in entries:
        path, status = fetch(e["url"], ix)
        rec = {"id": e["id"], "url": e["url"], "fetched": False, "http_status": status,
               "quote": e.get("quote", ""), "verified": False, "sha256": None}
        if path:
            raw = open(path, "rb").read()
            rec["fetched"] = True
            rec["sha256"] = hashlib.sha256(raw).hexdigest()
            text = strip_html(raw)
            with open(os.path.join(RAW, e["id"] + ".txt"), "w", encoding="utf-8") as f:
                f.write(text)
            q = normalise(e.get("quote", ""))
            if q:
                if len(q.split()) > 40:
                    rec["note"] = "quote longer than 40 words; not accepted"
                else:
                    rec["verified"] = q in text
        out.append(rec)
    with open(os.path.join(HERE, "sources.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=True)
    for r in out:
        print(r["id"], r["http_status"], "fetched=%s" % r["fetched"], "verified=%s" % r["verified"])
    print("requests so far:", ix["requests"])


if __name__ == "__main__":
    main()
