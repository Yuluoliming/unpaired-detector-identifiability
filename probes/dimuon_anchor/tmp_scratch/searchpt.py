import glob
for pat in ["12.7","10.8","9.4","39.9","49.6","1.3"]:
    print("====",pat)
    n=0
    for f in glob.glob("results/**/*.json",recursive=True):
        try:t=open(f,encoding="utf-8",errors="ignore").read()
        except:continue
        if pat in t:
            print(f); n+=1
            if n>=10: break
