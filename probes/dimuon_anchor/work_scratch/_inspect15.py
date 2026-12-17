
import glob,json
for p in glob.glob("results/**/*.json",recursive=True):
    t=open(p,errors="ignore").read()
    if "28.5" in t and ("headroom" in t or "0.066" in t):
        print("HIT",p, t[:300].replace("\n"," "))
