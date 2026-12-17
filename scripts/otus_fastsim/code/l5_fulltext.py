# -*- coding: utf-8 -*-
"""L5 full-text fetcher: ar5iv HTML first, arXiv PDF fallback; cached under lit/raw/fulltext/."""
import json, os, re, sys, time, html, io, urllib.parse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import requests
import lit_api as api
OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\lit\raw\fulltext"
os.makedirs(OUT, exist_ok=True)
UA = {"User-Agent": "otus-fastsim-lit-review/1.0 (academic literature survey)"}

def strip_html(h):
    h = re.sub(r"(?is)<(script|style|math)[^>]*>.*?</\1>", " ", h)
    h = re.sub(r"(?is)<sup[^>]*>.*?</sup>", sup_repl, h)
    h = re.sub(r"(?is)<(h1|h2|h3|h4|h5|h6|p|div|li|tr|br|section)[^>]*>", "\n", h)
    h = re.sub(r"(?s)<[^>]+>", " ", h)
    h = html.unescape(h)
    h = re.sub(r"[ \t]+", " ", h)
    h = re.sub(r"\n\s*\n+", "\n\n", h)
    return h.strip()

def sup_repl(m):
    return m.group(0)

def grab(url, kind, name, refresh=False):
    path = os.path.join(OUT, name)
    if os.path.exists(path) and not refresh:
        return open(path, encoding="utf-8").read(), True
    r = requests.get(url, headers=UA, timeout=120)
    r.raise_for_status()
    if url.endswith(".pdf") or r.headers.get("content-type", "").startswith("application/pdf"):
        from pdfminer.high_level import extract_text
        txt = extract_text(io.BytesIO(r.content))
    else:
        txt = strip_html(r.text)
    open(path, "w", encoding="utf-8").write(txt)
    api.log_query({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": "fulltext",
                   "query": url, "returned": len(txt), "total_available": "",
                   "raw": os.path.join("lit", "raw", "fulltext", name), "cached": False, "url": url})
    return txt, False

def get_one(pid, arx):
    if arx.startswith("INSPIRE:"):
        return None, "no-arxiv"
    txt, cached = None, False
    try:
        txt, cached = grab("https://ar5iv.labs.arxiv.org/html/" + arx, "html", pid + ".txt")
    except Exception as e:
        print("  ar5iv fail", pid, type(e).__name__, str(e)[:80])
    if not txt or len(txt) < 4000:
        try:
            txt, cached = grab("https://arxiv.org/pdf/" + arx, "pdf", pid + ".txt", refresh=True)
        except Exception as e:
            print("  pdf fail", pid, type(e).__name__, str(e)[:80])
    return txt, ("cached" if cached else "fetched")

if __name__ == "__main__":
    spec = json.load(open(sys.argv[1], encoding="utf-8"))
    for item in spec:
        pid, arx = item["pid"], item["arxiv"]
        t0 = time.time()
        txt, how = get_one(pid, arx)
        n = len(txt) if txt else 0
        print("%s %-14s %-8s %7d chars" % (pid, arx, how, n))
        if not how.startswith("cached"):
            time.sleep(3.3 if not arx.startswith("INSPIRE:") else 0.5)
