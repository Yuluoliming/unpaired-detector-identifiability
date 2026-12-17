import csv, numpy as np
def load(p):
    return list(csv.DictReader(open(p)))
a=load(r'D:/otus_program_data/dimuon_anchor/fsr_qed_generator_samples/noqed_20k.csv'); b=load(r'D:/otus_program_data/dimuon_anchor/fsr_qed_generator_samples/qed_20k.csv')
print(len(a),len(b))
for src,m0 in [('jpsi',3.0969),('psi2s',3.686097),('ups1s',9.4603),('ups2s',10.02326)]:
    x=np.array([float(r['m']) for r in a if r['source']==src])
    y=np.array([float(r['m']) for r in b if r['source']==src])
    if len(x)==0 or len(y)==0: continue
    print(src,len(x),len(y))
    for n,z in (('noqed',x),('qed',y)):
        q=np.percentile(z,[1,5,50,99])
        print(' ',n,'p1,p5,p50,p99',q,'min',z.min(),'max',z.max(),'frac_lo10',np.mean(z<m0-0.010),'frac_lo50',np.mean(z<m0-0.050))
    print('  max|diff sorted|',np.max(np.abs(np.sort(x)-np.sort(y))) if len(x)==len(y) else 'n/a')
