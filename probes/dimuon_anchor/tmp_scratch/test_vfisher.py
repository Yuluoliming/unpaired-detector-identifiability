import json, numpy as np
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cells=[c for c in d['cells'] if c['usable']]
G=np.array([[c['G_a0'],c['G_b'],c['G_eta'],c['G_phi']] for c in cells])
err=np.array([c['err_meas_pct']/100 for c in cells])
w=np.array([c['w_analytic_MeV'] for c in cells])/1000
M0=3.0969
theta=np.array(d['meta']['theta0'])
v=theta**2
y_model=G@v
y_meas=(np.array([c['sigma_meas_MeV'] for c in cells])/1000/M0)**2
for name,y in [('model',y_model),('meas',y_meas)]:
 A=G/(2*y*err)[:,None]
 F=A.T@A
 P=np.linalg.pinv(F)
 a0=theta[0]
 rel=0.5*np.sqrt(P[0,0])/a0**2*100
 print(name,'a0 rel %',rel,'marg all %', [100*np.sqrt(P[i,i]) for i in range(4)])
