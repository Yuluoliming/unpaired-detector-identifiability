# -*- coding: utf-8 -*-
import os,sys,json,re
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
import fitz
SRC="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/fulltext"; OUT="C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/raw/t2b/text"
os.makedirs(OUT,exist_ok=True)
for fn in sorted(os.listdir(SRC)):
    if not fn.lower().endswith(".pdf"): continue
    p=os.path.join(SRC,fn); doc=fitz.open(p)
    pages=[]
    for i,pg in enumerate(doc):
        pages.append("\n\n=== PAGE %d ===\n"%(i+1)+pg.get_text("text"))
    txt="".join(pages)
    out=os.path.join(OUT,fn[:-4]+".txt")
    open(out,"w",encoding="utf-8").write(txt)
    print(fn, "pages",len(doc), "chars",len(txt), "->",out)
