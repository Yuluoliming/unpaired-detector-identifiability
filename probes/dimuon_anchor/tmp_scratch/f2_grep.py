# -*- coding: utf-8 -*-
import subprocess,re,os
terms=['3.2','3.0','power','McNemar','Pythia','8.318','90.808','90.791']
for term in ['3.0','3.2','8.318','90.808','90.791','0.33','0.965','69.92','6.00']:
    print('='*20,term)
    hits=subprocess.run(['rg','-n','--glob','*.py','--glob','*.json','--glob','*.yaml','--glob','*.md','-F',term,'code','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/mc'],capture_output=True,text=True).stdout.splitlines()
    for h in hits[:12]: print(h)
    print('... total',len(hits))
