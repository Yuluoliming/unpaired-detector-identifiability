# -*- coding: utf-8 -*-
import glob,os
for f in glob.glob("results/**/*.json",recursive=True)+glob.glob("code/**/*.py",recursive=True):
    s=open(f,encoding="utf-8",errors="ignore").read()
    for p in ["1.196","19.6","separate toy","toy"]:
        if p in s:
            i=s.find(p)
            print(os.path.basename(f),p,repr(s[max(0,i-100):i+100])); break
