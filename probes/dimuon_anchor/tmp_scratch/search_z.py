# -*- coding: utf-8 -*-
import os
for root,dirs,files in os.walk('.'):
    if any(s in root for s in ('.git','release','tmp','__pycache__')): continue
    for fn in files:
        if fn.endswith(('.json','.csv','.md','.txt')):
            p=os.path.join(root,fn)
            try: t=open(p,encoding='utf-8',errors='ignore').read()
            except: continue
            if '90.808' in t:
                print(p)
