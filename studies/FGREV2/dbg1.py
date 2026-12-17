import os,sys,json
import numpy as np
from fglib import *
from fgmain import Run, BLKS
def main():
    INB=r'D:\otus_program_data\fgrev1_kit\smoke\inputs'
    R=Run(INB,r'C:\Users\AhrixMarin\Desktop\otus_program\studies\FGREV2\smoke_dbg')
    z=np.load(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\FGREV2\smoke\cache\rows.npz')
    for b in BLKS:
        R.rows1[b]=z[b+'_bin_pass1'];R.rows2[b]=z[b+'_bin_pass2'];R.setup_block(b,R.rows2[b])
    xs=R.x_stored
    g,_=R.grad_hess(xs,want_H=False)
    U=R.fd_dirs
    for k in range(5):
        gn=-2*U[k]@g
        row=[]
        for h in [1e-4,1e-5,1e-6,1e-7]:
            Fp,pp,prp,_=R.F(xs+h*U[k],detail=True);Fm,pm,prm,_=R.F(xs-h*U[k],detail=True)
            tot=(Fp-Fm)/(2*h)
            comp=[(np.array(pp[i])-np.array(pm[i]))/(2*h) for i in range(2)]
            row.append((h,tot,[c.tolist() for c in comp]))
        print(k,'gn',gn)
        for r in row: print('  h',r[0],'fd',r[1])
        print('  comp Z,J at 1e-6',row[2][2])
if __name__=='__main__': main()
