import json, io, sys
sys.stdout.reconfigure(encoding="utf-8")
rep=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_old_repro.json",encoding="utf-8"))
new=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json",encoding="utf-8"))
def cells_of(reg):
    c = rep["cells"] if "cells" in rep else None
    return c
print("repro keys:", list(rep.keys()))
print("new cells keys:", list(new["cells"].keys())[:12])
zc = rep["cells"] if "cells" in rep else rep["regions"]
print("zc type", type(zc), list(zc.keys())[:6] if isinstance(zc,dict) else None)
