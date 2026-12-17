import glob,json
for pat in ["3e-10","3\\times10^{-10}","3.0e-10","0.009","55","6.5e-06","5.5e-06","1.6e-4","0.16","0.9"]:
    hits=[]
    for f in glob.glob("results/**/*.json",recursive=True):
        try:t=open(f,encoding="utf-8",errors="ignore").read()
        except:continue
        if pat in t: hits.append(f)
    print(pat,len(hits),hits[:6])
