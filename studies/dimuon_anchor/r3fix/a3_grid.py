
import json, numpy as np, itertools
R='C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/'
z=np.load(R+'fisher_jacobian.npz')
J=z['J']; w=z['widths']; cells=z['cells'].astype(int)
a=json.load(open(R+'analytic_jacobian.json'))
th=np.array([0.009,3.3e-4,3e-4,1e-4])
err=[]
summ=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json'))['regions']['jpsi']
idx={}
for s in summ['slices']:
    ie=[0,.6,1.2,1.8].index(s['abseta'][0]); ip=[3.5,5,8,15,40].index(s['apt'][0])
    idx[(ie,ip)]=s
for c in cells:
    s=idx[(int(c[0]),int(c[1]))]
    f=s['fit']
    err.append(f['sigma_err']/f['sigma'] if s['usable'] else 1e9)
err=np.array(err)
Ja=np.array([c['J_analytic'] for c in a['cells']]); wa=np.array([c['w_analytic_MeV'] for c in a['cells']])/1000
def cond(A): return float(np.linalg.svd(A, compute_uv=False)[0]/np.linalg.svd(A, compute_uv=False)[-1])
print('mixed npz', cond(J), 'analytic', cond(Ja))
print('colscaled npz', cond(J*th), 'analytic', cond(Ja*th))
print('loglog npz', cond(J*th/w[:,None]), 'analytic', cond(Ja*th/wa[:,None]))
print('--- grid measured/flat ---')
for js,Jx,wx in (('npz',J,w),('analytic',Ja,wa)):
  for norm in ('mixed','colscaled','loglog'):
    for sel_nm,sel in (('20',np.ones(20,bool)),('19',err<1e8)):
      for e34 in ('exclude','flat1pct','0.445'):
        if sel.sum()==20:
          e=err.copy()
          if e34=='flat1pct': e=np.where(e<1e8,0.01,e)
          elif e34=='0.445': e=np.where(e<1e8,e,0.445)
        else:
          e=err[sel]
        for em in ('flat1pct','measured','flat0.43'):
          if em=='flat1pct': rel=np.full(sel.sum(),0.01)
          elif em=='flat0.43': rel=np.full(sel.sum(),0.0043)
          else: rel=e
          base={'mixed':Jx,'colscaled':Jx*th,'loglog':Jx*th/wx[:,None]}[norm]
          A=base[sel]/rel[:,None]
          c=cond(A)
          if abs(c-438)/438<0.02 or abs(c-2537)/2537<0.05 or abs(c-113)/113<0.01:
            print('HIT?', js,norm,sel_nm,e34,em,'cond=%.2f'%c)

