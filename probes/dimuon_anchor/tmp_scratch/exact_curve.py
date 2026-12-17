import json, numpy as np, time
d=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json'))
cells=[c for c in d['cells'] if c['usable']]
J=np.array([c['J_analytic'] for c in cells],float)
w=np.array([c['w_analytic_MeV'] for c in cells],float)/1000.0
rel=np.array([c['err_meas_pct'] for c in cells],float)/100.0
A=np.array([np.outer(j/ww/r,j/ww/r) for j,ww,r in zip(J,w,rel)])
N=len(A); size=1<<N
t=time.time()
F=np.zeros((size,4,4),dtype=np.float64)
for mask in range(1,size):
    low=mask & -mask
    idx=low.bit_length()-1
    F[mask]=F[mask^low]+A[idx]
print('fill',time.time()-t)
pc=np.array([bin(i).count('1') for i in range(size)],dtype=np.uint8)
t=time.time()
eigmin=np.empty(size,dtype=np.float64)
for s in range(0,size,65536):
    e=np.linalg.eigvalsh(F[s:s+65536])
    eigmin[s:s+65536]=e[:,0]
print('eig',time.time()-t)
floor=1/np.sqrt(eigmin[-1])
sig=1/np.sqrt(eigmin)
rows=[]
for k in range(4,20):
    v=sig[pc==k]/floor
    rows.append((k,len(v),float(v.min()),float(np.median(v)),float(np.percentile(v,5)),float(np.percentile(v,95)),float(v.max())))
print('floor',floor)
for r in rows: print(r)
med={r[0]:r[3] for r in rows}
for k in range(4,20):
    if med[k]<=1.4:
        print('median<=1.4 at',k); break
# npz curve
sel=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/selection_recheck.json'))
print('npz floor',sel['configs']['npz']['floor_all'])
for k in [4,5,6,8,10,12,14,16,18,19]:
    row=sel['configs']['npz']['curve'][str(k)] if 'curve' in sel['configs']['npz'] else None
    print('npz',k,row)
print(json.dumps(sel['configs']['analytic_theta0'],indent=1)[:1500])
