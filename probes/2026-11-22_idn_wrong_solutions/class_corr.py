# Probe: in the saved networks, the correlation of the two muons' residuals and the width of the mass response
# inside each region class of the pair (truth-based; orientation only).
import importlib.util, os, sys
import numpy as np
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\IDN-S1\idn_s1.py"
spec = importlib.util.spec_from_file_location("idn_s1", p); m = importlib.util.module_from_spec(spec); sys.modules["idn_s1"] = m; spec.loader.exec_module(m)
m.T.utf8_stdio()
s = m.stack(); lib, b5, trn, wd, E = s["L"], s["B5"], s["TR"], s["wd"], s["E"]
bar = np.abs(E["teta"]) < lib.ETA_SPLIT
cls = {"BB": bar[:, 0] & bar[:, 1], "BE": bar[:, 0] ^ bar[:, 1], "EE": ~bar[:, 0] & ~bar[:, 1]}
sel = E["part"] == lib.PART_T
qt = np.log(lib.pair_obs(E["xpt"], E["xeta"], E["xphi"])["m"] / E["tm"])
def row(cand):
    rc = E["tpt"] / cand["pt"] - 1.0
    qc = np.log(lib.pair_obs(cand["pt"], cand["eta"], cand["phi"])["m"] / E["tm"])
    out = []
    for c, k in cls.items():
        w = sel & k
        lim = 5.0 * lib.sig68(rc[w]); cc = np.clip(rc[w], -lim, lim)
        out.append("%s corr %+.2f single %.2f/%.2f massresp %.2f" % (c, np.corrcoef(cc[:, 0], cc[:, 1])[0, 1],
                   lib.sig68(rc[w, 0]) / lib.sig68(E["r"][w, 0]), lib.sig68(rc[w, 1]) / lib.sig68(E["r"][w, 1]), lib.sig68(qc[w]) / lib.sig68(qt[w])))
    return " | ".join(out)
print("true      ", row(lib.cand_true(E)))
print("I3 region ", row(m.inject(lib, E, m.INJECTIONS["I3_region"])))
recs = m.b5_records()
for arch, tr, n in (("flow_m", "unpaired", 4), ("mlp_l", "unpaired", 2), ("mlp_s", "unpaired", 2), ("fac_m", "unpaired", 2), ("flow_m", "paired", 1)):
    for r in [x for x in recs if x["arch"] == arch and x["training"] == tr][:n]:
        cand = trn.generate(b5.load_model(r["arch"], r["seed"], m.model_file(r)), wd["data"], E, r["seed"] + 1000, 0)
        print("%-6s %-8s %d" % (arch, tr, r["seed"] % 100), row(cand))
