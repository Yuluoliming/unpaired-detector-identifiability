
import sys, os, types, json
import numpy as np
sys.path.insert(0, os.path.join(os.getcwd(), "code"))
sys.path.insert(0, os.path.join(os.getcwd(), "repo", "src"))
import importlib.util
spec = importlib.util.spec_from_file_location("lad", os.path.join("code", "t8a_r3_ladder_onia.py"))
lad = importlib.util.module_from_spec(spec); spec.loader.exec_module(lad)

orig = lad.run_chain
calls = []
def wrapped(**kw):
    acc, diag = orig(**kw)
    calls.append({"keys": sorted(kw.keys()), "n_entries": diag["n_entries"],
                  "mrows": None if diag.get("matrix_rows") is None else diag["matrix_rows"].size,
                  "mw": None if diag.get("matrix_w") is None else float(np.sum(diag["matrix_w"])),
                  "nbins": diag.get("matrix_nbins"),
                  "w_sum": float(np.sum(np.asarray(kw.get("weight", [1.0]))) ) if kw.get("weight") is not None else None,
                  "n_pairs": diag["n_pairs"]})
    return acc, diag
lad.run_chain = wrapped

args = types.SimpleNamespace(region="jpsi", cap=20, n_os=3, n_boot=0, chunk=20000,
                             kernel=os.path.join("work","priors","fsr_v2","fsr_kernel_v2.npz"),
                             s6=False, s6_fraction=1.0, seed_bg=20261110, tag="dbg")
out = lad.run(args)
for i, c in enumerate(calls):
    print(i, c["keys"][:6], "entries", c["n_entries"], "n_pairs", c["n_pairs"],
          "rows", c["mrows"], "mw", c["mw"], "nbins", c["nbins"], "wsum", c["w_sum"])
