import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"scripts_bench")
import bench_common as bc
b = bc.load_block("jpsi", 2)
t = b["truth"]; r = b["reco"]
mu = bc.MUON_MASS_GEV
for name, v in (("truth", t), ("reco", r)):
    for i in (0, 4):
        p = np.linalg.norm(v[:, i:i+3], axis=1)
        e = v[:, i+3]
        on = np.sqrt(p*p + mu*mu)
        d = e - on
        print(name, "mu", i//4, "E-on E: mean %.6e std %.6e max|.| %.6e" % (d.mean(), d.std(), np.abs(d).max()),
              " | E-|p|/E mean rel %.3e" % np.mean((e-p)/e))
    E = v[:, 3] + v[:, 7]
    P = v[:, 0:3] + v[:, 4:7]
    m_direct = np.sqrt(np.maximum(E*E - (P*P).sum(1), 0))
    m_massless = np.sqrt(np.maximum(2*np.linalg.norm(v[:,0:3],axis=1)*np.linalg.norm(v[:,4:7],axis=1) - 2*(v[:,0:3]*v[:,4:7]).sum(1), 0))
    print(name, "mass direct mean %.6f  massless mean %.6f  stable mean %.6f" % (m_direct.mean(), m_massless.mean(), bc.mass_of(v).mean()))
