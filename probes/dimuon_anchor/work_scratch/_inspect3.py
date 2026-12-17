import json,glob,os,re
print("== z_anchor_corrected ==")
print(json.dumps(json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json")),indent=1)[:2500])
print("== files with sig_hi ==")
for p in glob.glob("results/**/*.json",recursive=True)+glob.glob("code/**/*.py",recursive=True)+glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/tables/*.tex"):
    try: t=open(p,errors="ignore").read()
    except: continue
    if "sig_hi" in t:
        print(p)
print("== configs near v26 ==")
for p in glob.glob("results/**/*v26*",recursive=True):
    print(p)
