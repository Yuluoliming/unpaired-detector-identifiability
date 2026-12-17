# -*- coding: utf-8 -*-
import csv,io,re,collections
rows=list(csv.DictReader(io.open("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/lit/venues.csv",encoding="utf-8-sig")))
def v(r): return (r["INSPIRE发表处"] or r["发表处"] or "").strip()
def fam(s):
    l=s.lower()
    if "eur.phys.j" in l or "european physical journal c" in l: return "Eur. Phys. J. C"
    if "phys.rev.d" in l or "physical review d" in l: return "Phys. Rev. D"
    if "phys.rev.lett" in l: return "Phys. Rev. Lett."
    if "jinst" in l: return "JINST"
    if "scipost phys" in l: return "SciPost Physics / Core"
    if "epj web conf" in l: return "EPJ Web Conf."
    if "nature" in l: return "Nature"
    if "nucl.instrum" in l: return "Nucl. Instrum. Meth. A"
    if "chin.phys" in l: return "Chin. Phys. C"
    if "sci.rep" in l: return "Sci. Rep."
    if "mach.learn" in l: return "Mach. Learn. Sci. Tech."
    if "j.phys.conf" in l: return "J. Phys. Conf. Ser."
    if "pos " in l: return "PoS"
    if "cms-pas" in l: return "CMS-PAS"
    if "iclr" in l: return "ICLR workshop"
    if "arxiv" in l or "preprint" in l or not s: return "arXiv preprint"
    return s
for k,n in collections.Counter(fam(v(r)) for r in rows).most_common(): print(n,k)
print("---")
for r in rows:
    if fam(v(r)) in ("Eur. Phys. J. C","Phys. Rev. D","JINST","SciPost Physics / Core","EPJ Web Conf."):
        print(fam(v(r)),r["编号"],v(r))
