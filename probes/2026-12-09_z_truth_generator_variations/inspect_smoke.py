import numpy as np, sys
sys.path.insert(0, "C:/Users/AhrixMarin/Desktop/otus_program/probes/2026-12-04_remaining_nonclosure")
import os; os.environ["CUDA_VISIBLE_DEVICES"]="-1"
D="D:/otus_program_data/probe_cache/z_truth_variations_2026-12-09/smoke/"
M=0.1056583745
def mass(pt1,e1,p1,pt2,e2,p2):
    E1=np.sqrt(pt1**2*np.cosh(e1)**2+M*M);E2=np.sqrt(pt2**2*np.cosh(e2)**2+M*M)
    return np.sqrt(np.clip(2*M*M+2*(E1*E2-pt1*pt2*(np.cos(p1-p2)+np.sinh(e1)*np.sinh(e2))),0,None))
for f in ["sm_F1","sm_F4","sm_F5","sm_P1"]:
    a=np.fromfile(D+f+".bin",dtype=np.float32).reshape(-1,22).astype(np.float64)
    m1=mass(a[:,3],a[:,4],a[:,5],a[:,7],a[:,8],a[:,9]); m2=mass(a[:,16],a[:,17],a[:,18],a[:,19],a[:,20],a[:,21])
    w=(a[:,0]>81)&(a[:,0]<101)
    print(f,len(a),"m-colm max",abs(m1-a[:,0]).max(),"|m_pre - m_boson| max %.3g med %.3g"%(abs(m2-a[:,11]).max(),np.median(abs(m2-a[:,11]))),
      "mean m1-m2 (win m1) %.4f"%(m1[w]-m2[w]).mean(),"frac m1==m2 (1e-9): %.4f"%(abs(m1-m2)<1e-9).mean(),"mean ngam %.3f"%a[:,12].mean(),
      "frac |m-mb|<1e-5 %.3f"%(abs(a[:,0]-a[:,11])<1e-5).mean(), "mean m %.4f mean mb %.4f"%(a[w,0].mean(),a[w,11].mean()))
