
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "repo", "src"))
from otus_fastsim.closure.keyedchain import run_chain
from otus_fastsim.closure.keyed_rng import event_key
from otus_fastsim.truth.fsr_kernel import FsrKernel
from otus_fastsim.closure.pseudo import load_b0
from otus_fastsim.anchors import fit as af
import numpy as np
rng=np.random.default_rng(1)
n=2000
pt1=rng.uniform(4,20,n); pt2=rng.uniform(4,20,n)
eta1=rng.uniform(-2,2,n); eta2=rng.uniform(-2,2,n)
phi1=rng.uniform(-3.14,3.14,n); phi2=rng.uniform(-3.14,3.14,n)
q1=np.ones(n); q2=-np.ones(n)
keys=event_key(np.arange(n))
lo,hi,bw=af.WINDOWS["jpsi"]
edges=np.linspace(lo,hi,int(round((hi-lo)/bw))+1)
model=load_b0()
kern=FsrKernel.load(os.path.join("work","priors","fsr_v2","fsr_kernel_v2.npz"),state="jpsi",variant="nominal")
fb=FsrKernel.load(os.path.join("work","priors","fsr_v2","fsr_kernel_v2.npz"),state="jpsi",variant="single")
kd={"mode":"redraw","apply":lambda a,b,e: kern.apply_entries(a,b,e),"sample":None}
acc,diag=run_chain(pt1=pt1,eta1=eta1,phi1=phi1,pt2=pt2,eta2=eta2,phi2=phi2,q1=q1,q2=q2,weight=np.ones(n),keys=keys,region="jpsi",n_os=3,model=model,mass=3.0969,accept=False,kernel=None,chunk=20000,coarse_edges=edges,coarse_bins=edges.size-1)
print("no-kernel entries",diag["n_entries"],"matrix",diag["matrix_w"].size,"sum",diag["matrix_w"].sum() if diag["matrix_w"].size else None)
