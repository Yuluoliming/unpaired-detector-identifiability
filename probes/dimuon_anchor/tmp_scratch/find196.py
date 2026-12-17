# -*- coding: utf-8 -*-
import glob,re,os
for f in glob.glob("results/**/*.json",recursive=True):
    s=open(f,encoding="utf-8").read()
    if "19.6" in s:
        i=s.find("19.6"); print(os.path.basename(f),repr(s[max(0,i-100):i+80]))
