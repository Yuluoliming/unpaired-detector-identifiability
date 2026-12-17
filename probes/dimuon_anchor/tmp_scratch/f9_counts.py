import numpy as np, json
z=np.load(r"D:/otus_program_data/dimuon_anchor/hists/anchor_mass_hists.npz")
print(list(z.keys())[:30])
edges=z["m_edges_z"].astype(float)
h=np.asarray(z["h_z"],dtype=float)
print("shape",h.shape,"edges",edges[:3],edges[-3:])
inc=h.sum(axis=(1,2))
c=0.5*(edges[:-1]+edges[1:])
for lo,hi in [(75,108),(76,106),(70,110),(76,108),(75,106)]:
    m=(c>=lo)&(c<=hi)
    print(lo,hi,"count",inc[m].sum(),"bins",m.sum())
print("sum all",inc.sum())
