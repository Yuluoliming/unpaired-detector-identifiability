import glob
for f in glob.glob("results/**/*.json",recursive=True):
    if "pdg" in f.lower() or "ztruth" in f.lower(): print(f)
print("--- docs mentions")
import re
t=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md",encoding="utf-8").read()
for m in re.finditer(r"6/36",t):
    print(t[max(0,m.start()-350):m.start()+350].encode("unicode_escape").decode()[:900])
