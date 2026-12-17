# Probe: in the true response of world F, is the width of a muon's residual the same for both charges, and
# does it depend on where the other muon is?  (Truth-based, orientation only.)
import importlib.util, sys
import numpy as np
p = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\IDN-S1\idn_s1.py"
spec = importlib.util.spec_from_file_location("idn_s1", p); m = importlib.util.module_from_spec(spec); sys.modules["idn_s1"] = m; spec.loader.exec_module(m)
m.T.utf8_stdio()
s = m.stack(); lib, E = s["L"], s["E"]
r, bar = E["r"], np.abs(E["teta"]) < lib.ETA_SPLIT
rng = np.random.default_rng(1)
def w(mask, col):
    x = r[mask, col]; b = [lib.sig68(rng.choice(x, x.size)) for _ in range(40)]
    return lib.sig68(x), float(np.std(b)), x.size
for name, sel in (("barrel", lambda c: bar[:, c]), ("endcap", lambda c: ~bar[:, c])):
    (wp, ep, n_p), (wn, en, n_n) = w(sel(0), 0), w(sel(1), 1)
    print("%s: width mu+ %.5f +- %.5f (n %d), mu- %.5f +- %.5f, ratio %.4f +- %.4f" % (name, wp, ep, n_p, wn, en, wp / wn, (wp / wn) * np.hypot(ep / wp, en / wn)))
for c, q in ((0, "mu+"), (1, "mu-")):
    o = 1 - c
    for name, own in (("barrel", bar[:, c]), ("endcap", ~bar[:, c])):
        (wa, ea, na), (wb, eb, nb) = w(own & bar[:, o], c), w(own & ~bar[:, o], c)
        print("%s in the %s: partner in barrel %.5f +- %.5f, partner in endcap %.5f +- %.5f, ratio %.4f +- %.4f" % (q, name, wa, ea, wb, eb, wa / wb, (wa / wb) * np.hypot(ea / wa, eb / wb)))
cc = np.clip(r, -5 * lib.sig68(r), 5 * lib.sig68(r)); print("correlation of the two residuals: %.4f" % np.corrcoef(cc[:, 0], cc[:, 1])[0, 1])
