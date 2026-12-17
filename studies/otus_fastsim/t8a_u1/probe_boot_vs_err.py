import importlib.util, time, os, json
import numpy as np
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
spec = importlib.util.spec_from_file_location("u1", os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code", "t8a_u1_k5_recheck.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
K, R = M.K, M.R
k5 = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify","T4c","K5_crosscheck.json")))
res={}
for state, side, cells in [("jpsi","FSR",["e0p0","e1p0"]), ("psi2s","noFSR",["e0p0"])]:
    sd, meta = M.load_cached(state, "biased", side)
    cmap = R.cell_index_map(sd); reg = K.REF_STATES[state]["region"]
    for lab in cells:
        c = [i for i,(ie,ip) in enumerate(M.CELLS) if R._cell_label(ie,ip)==lab][0]
        idx = cmap[c]
        acc,bm = M.bootstrap_errors(sd, idx, reg, 200, np.random.SeedSequence([M.SEED_BOOT, M.STATE_ORDER.index(state), M.SIDES.index(side), 100*M.CELLS[c][0]+M.CELLS[c][1]]))
        # K5 err
        cellk=[x for x in k5["peaks"][state]["sides"][side]["cells"] if x["label"]==lab][0]
        for m in M.MODELS:
            f = cellk["fits"][m]["biased"]
            out={}
            for key in ("mu","sigma"):
                arr=np.array(acc[m][key])
                out[key]={"k5_err":f.get(key+"_err"), "boot_std":float(arr.std(ddof=1)) if arr.size>2 else None, "n":int(arr.size)}
            res["%s/%s/%s/%s"%(state,side,lab,m)]=out
print(json.dumps(res,indent=1))
