
import sys, json
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
files = {
 "jpsi":  [("O", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_jpsi.npz", "jpsi"),
           ("E", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_e_jpsi_v7_nominal_nominal.npz", "jpsi")],
 "psi2s": [("O", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_psi2s.npz", "psi2s"),
           ("E", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_e_psi2s_v7_nominal_nominal.npz", "psi2s")],
 "ups":   [("O", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_o_conia_ups1s.npz", "ups"),
           ("E", r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\chain_e_ups1s_nominal_nominal_nominal.npz", "ups")],
}
ref = {"jpsi": (993711, 680278), "psi2s": (1686788, 1200141), "ups": (2824018, 2057684)}
out = {}
for st, rows in files.items():
    rec = {}
    for tag, path, reg in rows:
        d = np.load(path)
        pref = reg+"__" if (reg+"__global_bin") in d.files else ""
        gb = d[pref+"global_bin"]; ei = d[pref+"event_index"]; w = d[pref+"weight"]
        rec[tag] = dict(file=path.split("\\")[-1], n_entries=int(gb.size), n_events=int(ei.max())+1,
                        gb_max=int(gb.max()), w_sum=float(w.astype(np.float64).sum()),
                        w_min=float(w.min()), w_max=float(w.max()))
    rec["ref"] = dict(O=ref[st][0], E=ref[st][1])
    out[st] = rec
print(json.dumps(out, indent=1))
