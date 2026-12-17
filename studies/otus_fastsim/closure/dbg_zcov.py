import sys,numpy as np
sys.stdout.reconfigure(encoding='utf-8')
d=np.load('D:/otus_program_data/otus_fastsim/anchors/data_hist_v2.npz'); h=d['hist_z']; ed=d['edges_z']; lo=ed[:-1]
for r in (3,4,8,9,13,14,18,19):
    row=h[r]; tot=row.sum(); hi94=row[lo>=94].sum(); hi100=row[lo>=100].sum()
    nz=int((row>0).sum()); last=lo[row>0].max() if nz else float('nan')
    print('cell %2d sum %9.0f  >94GeV %8.0f (%4.1f%%)  >100GeV %6.0f  last_bin_x %.2f'%(r,tot,hi94,100*hi94/tot,hi100,last))