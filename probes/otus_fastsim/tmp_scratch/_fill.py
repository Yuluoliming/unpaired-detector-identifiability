# -*- coding: utf-8 -*-
import csv,json,os,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
def norm(s): return re.sub(r"[^a-z0-9]+","",(s or "").lower())
pool=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/b2b3_pool.json",encoding="utf-8"))
idx={}
for k,it in pool.items():
    idx.setdefault(norm(it.get("title")),it)
rows=list(csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv",encoding="utf-8-sig")))
chg=[]
for r in rows:
    it=idx.get(norm(r["标题"]))
    if it:
        if not r["arXiv"] and it.get("arxiv"): r["arXiv"]=it["arxiv"]; chg.append((r["编号"],"arxiv",r["arXiv"]))
        if not r["期刊或会议"] and it.get("journal"): r["期刊或会议"]=it["journal"]; chg.append((r["编号"],"j",r["期刊或会议"][:40]))
    if not r["期刊或会议"] and r["arXiv"]:
        r["期刊或会议"]="arXiv preprint"; chg.append((r["编号"],"j","arXiv preprint"))
with open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv","w",newline="",encoding="utf-8-sig") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("changed",len(chg))
for c in chg: print(*c)
