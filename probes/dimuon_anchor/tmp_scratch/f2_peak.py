# -*- coding: utf-8 -*-
import os,json
terms=['3.0964','3.0904','6.00','vertex','bin_center','peak_pos']
for root,dirs,files in os.walk('results'):
    for fn in files:
        if not fn.endswith('.json'): continue
        p=os.path.join(root,fn)
        try: t=open(p,encoding='utf-8').read()
        except: continue
        if any(x in t for x in terms):
            print(p)
            for term in terms:
                if term in t:
                    # print nearby key line
                    for i,line in enumerate(t.splitlines(),1):
                        if term in line: print('  ',i,line.strip()[:160]); break
