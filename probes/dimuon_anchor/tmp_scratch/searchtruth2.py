import glob,re
for pat in ["3\\times10^{-10}","3e-10","0.009 mrad","55~mrad","55 mrad","1.6\\times10^{-4}","5.5--6.5","6.5\\times10^{-6}"]:
    print("====",pat)
    for f in glob.glob("docs/**/*.md",recursive=True)+glob.glob("deliverables/*.md")+glob.glob("paper/*.tex"):
        try:t=open(f,encoding="utf-8",errors="ignore").read()
        except:continue
        if pat in t: print(f)
