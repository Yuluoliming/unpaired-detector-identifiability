# -*- coding: utf-8 -*-
"""B1: verify clues K1-K8 plus fulltext availability of P018/P040/P061/P173."""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code"))
import t2b_api as A  # noqa: E402
import lit_api  # noqa: E402


def inspire_abstract(md):
    for ab in (md.get("abstracts") or []):
        return " ".join((ab.get("value") or "").split())
    return ""


def norm_hit(hit):
    n = lit_api.inspire_norm(hit)
    md = hit.get("metadata", {})
    n["abstract"] = inspire_abstract(md)
    n["report_numbers"] = [r.get("value") for r in (md.get("report_numbers") or [])]
    n["pub_info"] = md.get("publication_info") or []
    n["dois"] = n.get("dois") or [d.get("value") for d in (md.get("dois") or [])]
    return n


def first_hits(q, tag, size=5):
    raw = lit_api.inspire_query(q, size=size, tag=tag)
    return [norm_hit(h) for h in A.inspire_hits(raw)]


def head_ok(url, timeout=45):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": lit_api.UA})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.geturl()
    except Exception as exc:  # noqa: BLE001
        return None, str(exc)


ids = ["2412.13872", "1206.4071", "1612.00796", "1501.07668",
       "2309.15912", "2309.06472", "2402.13684"]
ax = lit_api.arxiv_by_id(ids, tag="t2b_b1")
by_ax = {e["arxiv_id"]: e for e in ax["entries"]}
print("arxiv returned", len(ax["entries"]), sorted(by_ax))

k2_hits = first_hits("reportnumber:CMS-PAS-SMP-14-007", "t2b_k2", size=5)
if not k2_hits:
    k2_hits = first_hits("CMS-PAS-SMP-14-007", "t2b_k2b", size=5)
k4_hits = first_hits("MuScleFit", "t2b_k4", size=10)
k1_ins = first_hits("arxiv:2412.13872", "t2b_k1", size=3)
p018 = first_hits("recid:2785026", "t2b_p018", size=1)
rec = {}
for pid, aid in [("P040", "2402.13684"), ("P061", "2309.15912"),
                 ("P173", "2309.06472"), ("P116", "2410.15992")]:
    hs = first_hits("arxiv:" + aid, "t2b_" + pid.lower(), size=3)
    rec[pid] = hs[0] if hs else None
print("k2 hits", len(k2_hits), "k4 hits", len(k4_hits), "k1ins", len(k1_ins), "p018", len(p018))
for pid, v in rec.items():
    print(pid, v["recid"] if v else None, v["title"][:80] if v else "")

cr7 = A.crossref("Universally Sloppy Parameter Sensitivities in Systems Biology Models Gutenkunst 2007", rows=3, tag="k7")
cr8 = A.crossref("Structural and practical identifiability analysis of partially observed dynamical models by exploiting the profile likelihood Raue 2009", rows=3, tag="k8")
cr7n = [A.crossref_norm(i) for i in cr7["message"]["items"]]
cr8n = [A.crossref_norm(i) for i in cr8["message"]["items"]]

ft = {"P018": {}}
for pid, aid in [("P040", "2402.13684"), ("P061", "2309.15912"),
                 ("P173", "2309.06472"), ("P018", None)]:
    if aid:
        st, url = head_ok("https://ar5iv.labs.arxiv.org/html/" + aid)
        ft[pid] = {"ar5iv_status": st, "url": url}
        time.sleep(1.0)
p018_urls = []
if p018:
    for ln in (p018[0].get("dois") or []):
        p018_urls.append("https://doi.org/" + ln)
ft["P018"]["doi_links"] = p018_urls

out = {"arxiv": by_ax, "k1_inspire": k1_ins[:1], "k2": k2_hits, "k4": k4_hits,
       "p018": p018, "recids": rec, "crossref_k7": cr7n, "crossref_k8": cr8n,
       "fulltext": ft}
A.save("b1_results.json", out)
print("saved b1_results.json")
print(json.dumps({"k2": [{k: v for k, v in h.items() if k in ("recid", "title", "year", "arxiv_id", "report_numbers")} for h in k2_hits[:3]]}, ensure_ascii=False)[:800])
print(json.dumps({"k4": [{k: v for k, v in h.items() if k in ("recid", "title", "year", "arxiv_id")} for h in k4_hits[:4]]}, ensure_ascii=False)[:800])
print("K7", cr7n[0]["title"], cr7n[0]["doi"], cr7n[0]["year"])
print("K8", cr8n[0]["title"], cr8n[0]["doi"], cr8n[0]["year"])
