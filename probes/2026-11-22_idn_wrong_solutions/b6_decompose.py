# Probe: in the saved sym_m networks, how much of the width of a cell is noise (the same for both charges by
# construction) and how much is the spread of the noise-free part over the muons of the cell.  Orientation only.
import importlib.util, json, sys
import numpy as np
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/IDN-B6/idn_b6.py"
spec = importlib.util.spec_from_file_location("idn_b6", p); m = importlib.util.module_from_spec(spec); sys.modules["idn_b6"] = m; spec.loader.exec_module(m)
m.T.utf8_stdio()
s = m.stack(); lib, trn = s["L"], s["TR"]
wd = m.world(1, False); E = wd["E"]
bar = np.abs(E["teta"]) < lib.ETA_SPLIT
sel = E["part"] == lib.PART_T
cells = (("pos_bar", 0, bar[:, 0]), ("neg_bar", 1, bar[:, 1]), ("pos_end", 0, ~bar[:, 0]), ("neg_end", 1, ~bar[:, 1]))
recs = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/IDN-B6/S4_unpaired_runs.json", encoding="utf-8"))["runs"]
pair = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/IDN-B6/S2_paired_runs.json", encoding="utf-8"))["runs"]
print("columns: total width / true | noise width / true | width of the noise-free part / true     (cells: +barrel, -barrel, +endcap, -endcap)")
for tag, r in [("paired", pair[0])] + [("unpaired", x) for x in recs[:4]]:
    gen = m.load_model(r["arch"], r["seed"], m.model_path(m.P_MODELS, (r["arch"], r["training"], r["seed"])))
    a = trn.generate(gen, wd["data"], E, r["seed"] + 1000, 0)
    b = trn.generate(gen, wd["data"], E, r["seed"] + 2000, 0)
    ra, rb = E["tpt"] / a["pt"] - 1.0, E["tpt"] / b["pt"] - 1.0
    out = []
    for name, col, k in cells:
        w = sel & k
        st = lib.sig68(E["r"][w, col])
        out.append("%.2f|%.2f|%.2f" % (lib.sig68(ra[w, col]) / st, lib.sig68((ra[w, col] - rb[w, col]) / np.sqrt(2.0)) / st,
                                         lib.sig68(0.5 * (ra[w, col] + rb[w, col])) / st))
    print("%-8s %d  " % (tag, r["seed"] % 100) + "   ".join(out))
