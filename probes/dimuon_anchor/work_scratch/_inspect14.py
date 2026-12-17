
import glob,json,os
for p in glob.glob("results/**/*.json",recursive=True):
    t=open(p,errors="ignore").read()
    if "1.043" in t:
        print("HIT",p)
        print(t[:500].replace("\n"," "))
        print("---")
