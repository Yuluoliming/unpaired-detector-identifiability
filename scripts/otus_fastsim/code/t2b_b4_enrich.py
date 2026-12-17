# -*- coding: utf-8 -*-
"""Fill missing arXiv/journal/category in lit/catalog_t2b.csv by exact-title arXiv queries.
Metadata only from arXiv API; raw responses saved. Skips rows where no title match >=0.92."""
import csv,os,sys,re,time,json,difflib
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t2b_api as A
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv",encoding="utf-8-sig")))
def norm(s): return re.sub(r"[^a-z0-9]+","",(s or "").lower())
def clean(t):
    t=re.sub(r"\$[^$]*\$"," ",t or ""); t=re.sub(r"\\[a-zA-Z]+"," ",t)
    return re.sub(r"\s+"," ",t).strip()
changed=[]; report=[]
for r in rows:
    need_arx=not r["arXiv"]; need_j=not r["期刊或会议"]
    if not (need_arx or need_j): continue
    q='ti:"%s"'%clean(r["标题"]).replace('"'," ")[:180]
    try:
        items=A.lit_api.arxiv_query(q,max_results=3,tag="t2b_title_"+r["编号"])["entries"]
    except Exception as e:
        report.append((r["编号"],"ERR",str(e)[:120])); continue
    best=None; bs=0
    for it in items:
        s=difflib.SequenceMatcher(None,norm(clean(it["title"])),norm(clean(r["标题"]))).ratio()
        if s>bs: bs=s; best=it
    if not best or bs<0.92:
        report.append((r["编号"],"NOMATCH",round(bs,2),best["title"][:60] if best else "")); continue
    if need_arx and best.get("arxiv_id"): r["arXiv"]=best["arxiv_id"]
    if need_j and best.get("journal_ref"): r["期刊或会议"]=best["journal_ref"]
    if not r["类别"] and best.get("primary_category"): r["类别"]=best["primary_category"]
    if not r["期刊或会议"]: r["期刊或会议"]="arXiv preprint"
    changed.append((r["编号"],best.get("arxiv_id"),round(bs,2),r["期刊或会议"][:50]))
    time.sleep(3.3)
with open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("changed",len(changed),"report",len(report))
for x in changed: print("CHG",*x)
for x in report: print("MISS",*x)
json.dump({"changed":changed,"miss":report},open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b4_enrich.json","w"),ensure_ascii=False,indent=1)
