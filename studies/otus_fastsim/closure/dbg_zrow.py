import json,sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d=np.load('D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz'); h=d['hist_z']; ed=d['edges_z']
for r in range(8,20):
    row=h[r]; s=row.sum()
    if s==0: continue
    lo=ed[:-1]; i=np.argmax(row)
    print('row',r,'sum %.0f'%s,'argmax x %.2f cnt %.0f'%(ed[:-1][i],row[i]),'sum>93 %.0f'%row[lo>=93].sum(),'nonzero bins',int((row>0).sum()))