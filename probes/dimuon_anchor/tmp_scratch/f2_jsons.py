# -*- coding: utf-8 -*-
import json,os
for fn in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/same_estimator_rerun.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fwhm_systematics.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_estimators/w0_background_fraction.json','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_isolation.json']:
    print('='*20,fn)
    if not os.path.exists(fn): print('MISSING'); continue
    d=json.load(open(fn,encoding='utf-8'))
    def walk(o,p='',depth=0):
        if depth>3: return
        if isinstance(o,dict):
            for k,v in o.items():
                print('  '*depth,p+'/'+k,type(v).__name__,repr(v)[:110] if not isinstance(v,(dict,list)) else ('len=%d'%len(v)))
                walk(v,p+'/'+k,depth+1)
        elif isinstance(o,list) and o and depth<3:
            print('  '*depth,p+'[0]',type(o[0]).__name__,repr(o[0])[:120])
    walk(d)
