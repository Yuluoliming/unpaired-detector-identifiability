# -*- coding: utf-8 -*-
import re, csv, json
from pathlib import Path
import sys
sys.path.insert(0,"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools")
import extract_paper_numbers as E
raw=Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
text=E.mask_command_args(E.mask_comments(raw))
# corrected plain regex: allow trailing period when not followed by digit
NEW=re.compile(r"(?<![\w.^{])[+\-\u2212]?(?:\d{1,3}(?:,\d{3})+|\d{1,3}(?:\{,\}\d{3})+|\d+(?:\.\d+)?|\.\d+)(?![\w^]|\.\d)")
# replicate the existing span logic but only plain tokens, and only in body ranges
text_c=E.mask_comments(raw)
b0=text_c.index(E.BODY_START)+len(E.BODY_START); b1=text_c.index(E.BIB_START)
b2=text_c.index(E.BIB_END)+len(E.BIB_END); b3=text_c.index(E.BODY_END)
ranges=[(b0,b1),(b2,b3)]
old={int(r["occ_id"].split("_")[1]):(int(json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences_pos.json").read_text())[r["occ_id"]]),r["text"]) for r in csv.DictReader(open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv",encoding="utf-8"))}
oldpos={p for p,t in old.values()}
news=[]
for m in NEW.finditer(text):
    s=m.start()
    if not any(a<=s<b for a,b in ranges): continue
    tok=m.group(0)
    if tok[:1] in "-\u2212" and s>0 and text[s-1] in "-\u2212": continue
    if s in oldpos: continue
    # skip if inside existing token span
    inside=False
    for p,t in old.values():
        if p<=s<p+len(t): inside=True; break
    if inside: continue
    news.append((s,tok,raw.count("\n",0,s)+1))
print("missed",len(news))
for x in news[:80]: print(x[2],x[1],repr(raw[max(0,x[0]-35):x[0]+len(x[1])+15]))
