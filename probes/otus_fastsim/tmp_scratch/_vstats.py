# -*- coding: utf-8 -*-
import csv,io,collections,re
rows=list(csv.DictReader(io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/venues.csv",encoding="utf-8-sig")))
print("N",len(rows))
def venue(r):
    return (r["INSPIRE发表处"] or r["发表处"] or "").strip()
pub=[]; pre=[]
for r in rows:
    v=venue(r)
    low=v.lower()
    if (not v) or ("arxiv" in low) or ("preprint" in low) or v=="—":
        pre.append(r)
    else: pub.append(r)
print("published",len(pub),"preprint/unknown",len(pre))
print("\nby year")
for k,v in sorted(collections.Counter(r["INSPIRE年份"] or r["年份"] for r in rows).items()): print(k,v)
print("\nby venue (top)")
def norm(v):
    v=re.sub(r"\s+"," ",v)
    return v
for k,v in collections.Counter(norm(venue(r)) for r in pub).most_common(30): print(v,k)
print("\nby topic")
for k,v in collections.Counter(r["主题"] for r in rows).most_common(): print(k,v)
print("\npreprints:")
for r in pre: print(r["编号"],r["年份"],r["发表处"],r["arXiv"])
