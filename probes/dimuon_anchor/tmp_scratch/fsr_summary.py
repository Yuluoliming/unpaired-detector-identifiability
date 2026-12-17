import pandas as pd, numpy as np
p=r'D:\otus_program_data\dimuon_anchor\fsr_qed_generator_samples\fsr_gun_decay3.csv'
d=pd.read_csv(p)
print(len(d))
for c in ('x1','x2'):
    print(c, np.percentile(d[c],[0,1,5,50,95,100]), (d[c]>1).mean())
print(d.groupby(['source','pt_in']).agg(n=('x1','size'),p5=('x1',lambda s: np.percentile(s,5)),med=('x1','median'),xmax=('x1','max'),ng=('n_gamma','mean')).to_string())
print(d[['pstar_pre1','pstar_pre2','pstar_post1','pstar_post2']].head())
