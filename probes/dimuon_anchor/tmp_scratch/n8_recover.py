# -*- coding: utf-8 -*-
import re, csv, json, sys
from pathlib import Path
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/"code"/"tools"))
import extract_paper_numbers as E
raw=(ROOT/"paper"/"main.tex").read_text(encoding="utf-8")
text=E.mask_command_args(E.mask_comments(raw))
NEW=re.compile(r"(?<![\w.^{])[+\-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?:\{,\}\d{3})+|\d+(?:\.\d+)?|\.\d+)(?![\w^]|\.\d)")
text_c=E.mask_comments(raw)
b0=text_c.index(E.BODY_START)+len(E.BODY_START); b1=text_c.index(E.BIB_START)
b2=text_c.index(E.BIB_END)+len(E.BIB_END); b3=text_c.index(E.BODY_END)
ranges=[(b0,b1),(b2,b3)]
csvp=ROOT/"docs"/"paper_numbers"/"occurrences.csv"
rows=list(csv.DictReader(csvp.open(encoding="utf-8",newline="")))
pos=json.loads((ROOT/"docs"/"paper_numbers"/"occurrences_pos.json").read_text(encoding="utf-8"))
oldpos={int(pos[r["occ_id"]]) for r in rows}
def line_of(p): return raw.count("\n",0,p)+1
byline={}
for r in rows: byline.setdefault(int(r["line"]),r)
miss=[]
for m in NEW.finditer(text):
    s=m.start()
    if not any(a<=s<b for a,b in ranges): continue
    tok=m.group(0)
    if tok[:1] in "-\u2212" and s>0 and text[s-1] in "-\u2212": continue
    if s in oldpos: continue
    if any(int(pos[r["occ_id"]])<=s<int(pos[r["occ_id"]])+len(r["text"]) for r in rows): continue
    miss.append((s,tok))
miss.sort()
def collapse(s): return re.sub(r"\s+"," ",s).strip()
newrows=[]; newpos={}
for k,(p,tok) in enumerate(miss):
    ln=line_of(p)
    ref=byline.get(ln) or {}
    lo=max(0,p-140); hi=min(len(text),p+len(tok)+140)
    ctx=collapse(text[lo:hi])
    q=ctx.find(tok)
    if q>=0:
        left=ctx[max(0,q-60):q]; right=ctx[q+len(tok):q+len(tok)+60]
        ctx=(("..." if q>60 else "")+left+tok+right+("..." if q+len(tok)+60<len(ctx) else ""))
    oid="occ_%04d"%(len(rows)+k+1)
    newpos[oid]=p
    newrows.append({"occ_id":oid,"line":ln,"section":ref.get("section",""),"subsection":ref.get("subsection",""),"env":ref.get("env","body"),"text":tok,"value":E.parse_value(tok),"context":ctx})
rows.extend(newrows)
with csvp.open("w",encoding="utf-8",newline="") as f:
    w=csv.DictWriter(f,fieldnames=["occ_id","line","section","subsection","env","text","value","context"])
    w.writeheader(); w.writerows(rows)
pos.update(newpos)
(ROOT/"docs"/"paper_numbers"/"occurrences_pos.json").write_text(json.dumps(pos,ensure_ascii=False,indent=0),encoding="utf-8")
from collections import Counter
summ=json.loads((ROOT/"docs"/"paper_numbers"/"extraction_summary.json").read_text(encoding="utf-8"))
summ["n_occurrences"]=len(rows)
summ["n_plain"]=summ.get("n_plain",0)+len(newrows)
summ["env_counts"]=dict(Counter(r["env"] for r in rows))
summ["section_counts"]=dict(Counter(r["section"] for r in rows))
summ["recovery_note"]="N1 extractor missed sentence-final decimals whose closing period followed the token; recovered rows appended 2026-11-04 with ids occ_%04d..occ_%04d"%(len(rows)-len(newrows)+1,len(rows))
(ROOT/"docs"/"paper_numbers"/"extraction_summary.json").write_text(json.dumps(summ,ensure_ascii=False,indent=2),encoding="utf-8")
print("recovered",len(newrows),"total",len(rows))
for r in newrows: print(r["occ_id"],r["line"],r["section"],r["env"],r["text"],"|",r["context"][:110])
