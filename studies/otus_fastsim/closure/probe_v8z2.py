import json,sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V8_uncorrected_partial.json',encoding='utf-8'))
v3=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V3_z_errors.json',encoding='utf-8'))
u4=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json',encoding='utf-8'))
z4={k:v for k,v in u4['cells'].items() if isinstance(v,dict) and 'nominal' in v}
for lab,c in d['regions']['z']['cells'].items():
    p=z4[lab]['nominal']['params']
    print(lab,'b0 %.2f L %.1f A %.1f'%(p['b0'],p['b1'],p['A']),'pred_sum %.0f'%c['pred_sum'])
    for t in ('nobkg','bkg'):
        r=c.get(t,{})
        print('   ',t,r.get('chi2_ndf'),r.get('at_bound'))
h=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist/z_fsr_v8.npz')['hist']
ed=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist/z_fsr_v8.npz')['edges']
ce=0.5*(ed[:-1]+ed[1:])
for lab,ij in [('e0_p3',3),('e1_p3',8),('e3_p4',19)]:
    y=h[ij]; m=(ce>81)&(ce<101); yy=y[m]; x=ce[m]
    w=yy/yy.sum(); mu=(x*w).sum(); sd=np.sqrt(((x-mu)**2*w).sum());
    print('direct',lab,'sum %.0f median %.2f mean %.2f sd %.2f'%(yy.sum(),x[np.searchsorted(np.cumsum(w),0.5)],mu,sd))