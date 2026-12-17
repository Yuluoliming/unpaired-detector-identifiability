import json, numpy as np
u=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json',encoding='utf-8'))
uc=u['cells']['ups1s']
for lab in ['e0_p2','e1_p2','e2_p2','e3_p2','e0_p3']:
    c=uc[lab]; nm=c['nominal']; p=nm['params']
    print(lab,'A_1S',round(p['A_1S'],2),'mu_1S',round(p['mu_1S'],4),'sig',round(p['sigma_1S'],4),'yields',{k:round(v,2) for k,v in nm['yields'].items()},'usable',c.get('usable'))
v2=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V2_alpha_n.json',encoding='utf-8'))
print('jpsi alpha,n', v2['states']['jpsi']['final'], v2['states']['psi2s']['final'])
print('psi2s e0_p2 params', v2['data_tables']['psi2s']['cells']['e0_p2']['nominal']['params'])
print('psi2s yields', v2['data_tables']['psi2s']['cells']['e0_p2']['nominal']['yields'])
print('jpsi yields', v2['data_tables']['jpsi']['cells']['e0_p2']['nominal']['yields'])