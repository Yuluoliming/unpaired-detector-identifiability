import glob
for pat in ["828","4.00","1.51","14.6","1.372","2.03","2.18"]:
    print("====",pat)
    n=0
    for f in glob.glob("results/**/*.json",recursive=True)+glob.glob("docs/*.md")+glob.glob("docs/**/*.md",recursive=True):
        try:t=open(f,encoding="utf-8",errors="ignore").read()
        except:continue
        if pat in t:
            print(f); n+=1
            if n>=8: break
