
import sys, os, types
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "code"))
sys.path.insert(0, os.path.join(os.getcwd(), "repo", "src"))
import importlib.util
spec = importlib.util.spec_from_file_location("lad", os.path.join("code","t8a_r3_ladder_onia.py"))
lad = importlib.util.module_from_spec(spec); spec.loader.exec_module(lad)
from otus_fastsim.anchors import cells as cellgrid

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
d = store[0]
cols = d["matrix_cols"]
print("cols dtype", cols.dtype, "min", cols.min(), "max", cols.max(), "n", cols.size)
c = np.bincount(cols, weights=d["matrix_w"], minlength=20*1900)
print("bincount sum", c.sum(), "nonzero", np.count_nonzero(c))
ids = [cellgrid.cell_index(i,j) for (i,j) in cellgrid.cells_for("onia")]
print("ids", ids)
h = c.reshape(20,1900)
print("h[ids].sum", h[ids].sum(), "shape", h[ids].shape)
print("h rows nonzero", {k:int(np.count_nonzero(h[k])) for k in ids})
