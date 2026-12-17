import glob
for pat in ["55.","0.009","1.6e-4","1.6e-04","5e-07","5e-7","3.01","10.0","6.5e-06","5.5e-06"]:
    hits=[]
    for f in glob.glob("results/**/*.json",recursive=True):
        try:t=open(f,encoding="utf-8",errors="ignore").read()
        except:continue
        if pat in t: hits.append(f)
    print(pat,len(hits),hits[:8])
