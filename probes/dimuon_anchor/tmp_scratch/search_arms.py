# -*- coding: utf-8 -*-
import glob
for p in glob.glob("results/**/*.json",recursive=True):
    s=open(p,encoding="utf-8",errors="ignore").read()
    if "1.063" in s or "-7.8" in s or "0.940" in s:
        print(p)
