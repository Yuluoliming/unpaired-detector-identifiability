import os,sys,json
import numpy as np
from fglib import *
from fgmain import Run, BLKS
def main():
    INB=r'D:\otus_program_data\fgrev1_kit\inputs'
    OUT=r'C:\Users\AhrixMarin\Desktop\otus_program\studies\FGREV2'
    R=Run(INB,OUT)
    z=np.load(OUT+r'\cache\rows.npz')
    for b in BLKS:
        R.rows1[b]=z[b+'_bin_pass1'];R.rows2[b]=z[b+'_bin_pass2'];R.setup_block(b,R.rows2[b])
    g=np.load(OUT+r'\out_gradient.npz')
    xs=R.x_stored; U=R.fd_dirs
    res={}
    for k in [0,4]:
        gn=float(g['directional_gn'][k]); row={}
        for h in [1e-6,1e-7]:
            fd=(R.F(xs+h*U[k])-R.F(xs-h*U[k]))/(2*h)
            row['h=%g'%h]=dict(fd=float(fd),gn=gn,diff=float(fd-gn))
        res['dir%d'%k]=row
        print(k,row,flush=True)
    json.dump(res,open(OUT+r'\extra_fd_small_h.json','w'),indent=1)
if __name__=='__main__': main()
