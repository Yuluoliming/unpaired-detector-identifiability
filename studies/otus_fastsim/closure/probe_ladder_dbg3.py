
import sys, os, types
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "code"))
sys.path.insert(0, os.path.join(os.getcwd(), "repo", "src"))
import importlib.util
spec = importlib.util.spec_from_file_location("lad", os.path.join("code","t8a_r3_ladder_onia.py"))
lad = importlib.util.module_from_spec(spec); spec.loader.exec_module(lad)
orig = lad.run_chain
store = {}
def wrapped(**kw):
    acc, diag = orig(**kw)
    store[len(store)] = diag
    return acc, diag
lad.run_chain = wrapped
args = types.SimpleNamespace(region="jpsi", cap=20, n_os=3, n_boot=0, chunk=20000,
                             kernel=os.path.join("work","priors","fsr_v2","fsr_kernel_v2.npz"),
                             s6=False, s6_fraction=1.0, seed_bg=20261110, tag="dbg")
out = lad.run(args)
for i, d in store.items():
    c = d["matrix_cols"]
    print(i, "n", c.size, "min", c.min() if c.size else None, "max", c.max() if c.size else None, "neg", int(np.count_nonzero(c<0)))
