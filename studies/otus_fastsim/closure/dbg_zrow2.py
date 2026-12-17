import sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d=np.load('D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz'); h=d['hist_z']; ed=d['edges_z']
for r in (3,4):
    row=h[r]; lo=ed[:-1]
    print('row',r,'sum %.0f'%row.sum(),'nonzero',int((row>0).sum()),'max x',lo[np.argmax(row)],'max',row.max())
    for xx in (70,75,80,85,88,90,92,94,96,100,105,109):
        i=int(round((xx-70)/0.02)); print('   x %.0f'%xx, row[i])