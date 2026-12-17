# -*- coding: utf-8 -*-
"""B5: collect venue metadata for T2 core 40 + B4 new reads via INSPIRE, write lit/venues.csv."""
import os,sys,json,re,csv,io,time
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
sys.path.insert(0,r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code")
import t2b_api as A
RAW="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/venues"; os.makedirs(RAW,exist_ok=True)

def load(f):
    return list(csv.DictReader(io.open(f,encoding="utf-8-sig")))

core=[r for r in load("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog.csv")]
byid={r["编号"]:r for r in core}
# core ids from core_annotated
txt=io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/core_annotated.md",encoding="utf-8").read()
core_ids=re.findall(r"^###\s+(P\d+)",txt,flags=re.M)
newids=["K1","K2","K3","P061","P173","P409","P410","P418","P419","P422"]
t2b={r["编号"]:r for r in load("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/catalog_t2b.csv")}
seeds={r["线索编号"]:r for r in load("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/seeds_t2b.csv")}

rows=[]
for pid in core_ids:
    r=byid.get(pid)
    if not r: print("MISSING core",pid); continue
    rows.append({"编号":pid,"标题":r["标题"],"年份":r["年份"],"发表处":r["期刊或会议"],
                 "主题":r["所属主题"],"arXiv":r["arXiv"],"来源":"T2 core 40"})
for pid in newids:
    if pid.startswith("K"):
        s=seeds[pid]
        rows.append({"编号":pid,"标题":s["标题"],"年份":s["年份"],"发表处":s["期刊"],
                     "主题":"C1" if pid=="K1" else "C2","arXiv":s["arXiv"],"来源":"B4 new"})
    else:
        r=t2b.get(pid) or byid.get(pid)
        rows.append({"编号":pid,"标题":r["标题"],"年份":r["年份"],"发表处":r["期刊或会议"],
                     "主题":r["所属主题"],"arXiv":r["arXiv"],"来源":"B4 new"})
# dedupe by id
seen=set(); uniq=[]
for r in rows:
    if r["编号"] in seen: continue
    seen.add(r["编号"]); uniq.append(r)
rows=uniq
print("rows",len(rows))

def arx(r):
    a=(r.get("arXiv") or "").strip()
    if a and a!="—" and re.match(r"^\d{4}\.\d{4,5}$",a): return a
    return ""
batches=[]; cur=[]
for r in rows:
    if arx(r): cur.append(r)
    if len(cur)>=20: batches.append(cur); cur=[]
if cur: batches.append(cur)

ins={}
for i,b in enumerate(batches):
    q=" or ".join("arxiv:"+arx(r) for r in b)
    res=A.lit_api.inspire_query(q,size=100,fields="titles,arxiv_eprints,publication_info,dois,earliest_date",tag="b5_ins_%d"%i)
    json.dump(res,io.open(os.path.join(RAW,"ins_batch%d.json"%i),"w",encoding="utf-8"),ensure_ascii=False,indent=1)
    hits=res.get("hits",{}).get("hits",[])
    print("batch",i,"q",len(b),"hits",len(hits))
    for h in hits:
        md=h.get("metadata",{})
        aids=[e.get("value") for e in md.get("arxiv_eprints",[]) if e.get("value")]
        for a in aids:
            pub=(md.get("publication_info") or [{}])[0]
            jr=" ".join(str(x) for x in [pub.get("journal_title",""),pub.get("journal_volume",""),
                     "(%s)"%pub.get("year") if pub.get("year") else "",
                     pub.get("artid") or pub.get("page_start") or ""] if x)
            ins[a]={"recid":str(md.get("id","")),"journal":jr,"year":pub.get("year"),
                    "doi":(md.get("dois") or [{}])[0].get("value","") if md.get("dois") else ""}
    time.sleep(1.3)

for r in rows:
    a=arx(r); meta=ins.get(a)
    r["INSPIRE记录号"]=meta["recid"] if meta else ""
    r["INSPIRE发表处"]=meta["journal"] if meta else ""
    r["INSPIRE年份"]=meta["year"] if meta else ""
    r["DOI"]=meta["doi"] if meta else ""
    r["数据来源"]="INSPIRE publication_info" if meta and meta["journal"] else ("INSPIRE 命中但无发表信息" if meta else "INSPIRE 未命中（保留目录元数据）")

with io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/venues.csv","w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["编号","标题","年份","发表处","主题","arXiv","INSPIRE记录号","INSPIRE发表处","INSPIRE年份","DOI","数据来源","来源"])
    w.writeheader(); w.writerows(rows)
print("wrote lit/venues.csv",len(rows),"with INSPIRE",sum(1 for r in rows if r["INSPIRE记录号"]))
for r in rows: print(r["编号"],"|",r["发表处"][:60],"|",r["INSPIRE发表处"][:60],"|",r["数据来源"])
