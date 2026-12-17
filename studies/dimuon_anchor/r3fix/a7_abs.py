
import sys, json, numpy as np, itertools, math
sys.path.insert(0,'code')
import importlib
m=importlib.import_module('ml.analytic_jacobian')
a=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cells=a['cells']
th=np.array(a['meta']['theta0'])
z=np.load('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_jacobian.npz'); Jn=z['J']; wn=z['widths']; cn=z['cells'].astype(int)
Ja=np.array([c['J_analytic'] for c in cells]); wa=np.array([c['w_analytic_MeV'] for c in cells])/1000
err_abs=np.array([ (c['err_meas_pct']/100)*c['w_analytic_MeV']/1000 if c['usable'] else np.nan for c in cells])
print('err_abs GeV', err_abs[:5], 'nan count', np.isnan(err_abs).sum())
def sub(A, k, w):
    n=A.shape[0]; out=[]
    for idx in itertools.combinations(range(n),k):
        B=A[list(idx)]
        ev=np.linalg.eigvalsh(B.T@B)
        out.append(1/math.sqrt(max(ev[0],1e-300)))
    return np.array(out)
for name,J in (('npz',Jn),('analytic',Ja)):
    A=J/err_abs[:,None]
    ok=~np.isnan(err_abs)
    A20=A[ok]
    F=A20.T@A20; floor=1/math.sqrt(np.linalg.eigvalsh(F)[0])
    for k in (4,5):
        v=sub(A[ok],k,None)
        print('%s k=%d best=%.4g median=%.4g floor20=%.4g ratio=%.3f' % (name,k,v.min(),np.median(v),floor,v.min()/floor))
