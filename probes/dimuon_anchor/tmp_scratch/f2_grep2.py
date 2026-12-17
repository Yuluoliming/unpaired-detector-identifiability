# -*- coding: utf-8 -*-
import os,re
terms=['8.318','90.808','90.791','0.33','0.965','69.92','McNemar','power','Pythia']
exts={'.py','.json','.yaml','.yml','.md','.tex','.csv'}
for term in terms:
    print('='*15,term)
    n=0
    for root,dirs,files in os.walk('.'):
        dirs[:]=[d for d in dirs if d not in ('.git','release','release_backup','tmp','.dsh-meow','paper')]
        for fn in files:
            if os.path.splitext(fn)[1] not in exts: continue
            p=os.path.join(root,fn)
            try: t=open(p,encoding='utf-8',errors='ignore').read()
            except: continue
            if term in t:
                n+=1
                if n<=12:
                    for i,line in enumerate(t.splitlines(),1):
                        if term in line:
                            print(f'{p}:{i}: {line[:180]}'); break
    print('files',n)
