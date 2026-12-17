import sys, time
from ssbkg import *
r = sys.argv[1]; t0 = time.time()
s = SPEC[r]; c, low, high, win, x = regions(r)
sh = np.load(r"D:\otus_program_data\weights_background_review_kit\bkg\signal_shapes.npz")
assert list(sh[r + "_cells"]) == s["cells"] and np.allclose(sh[r + "_edges"], edges(r))
Fh = sh[r + "_hist"].astype(float)
Ho, so, no = hist_resonance(r, "os"); Hs, ss, ns = hist_resonance(r, "ss")
res = {r + "_os_hist": Ho, r + "_ss_hist": Hs}
names = ["const_n_s","const_k0","const_chi2","const_bkg_count","const_bkg_mean","const_bkg_variance","linear_n_s","linear_k0","linear_k1","linear_chi2","linear_bkg_count","linear_bkg_mean","linear_bkg_variance","low_k0","low_k0_error","high_k0","high_k0_error"]
for n in names: res[r + "_" + n] = np.full(len(s["cells"]), np.nan)
rows = {}
for i in range(len(s["cells"])):
    d, t, f = Ho[i], Hs[i], Fh[i] / Fh[i].sum()
    fm = low | high
    for lv, lin in (("const", False), ("linear", True)):
        F = fit(d, t, f, fm, win, c, x, lin); co = F["co"]
        res[f"{r}_{lv}_n_s"][i] = co[0]; res[f"{r}_{lv}_k0"][i] = co[1]; res[f"{r}_{lv}_chi2"][i] = F["chi2"]
        if lin: res[f"{r}_linear_k1"][i] = co[2]
        res[f"{r}_{lv}_bkg_count"][i], res[f"{r}_{lv}_bkg_mean"][i], res[f"{r}_{lv}_bkg_variance"][i] = bkg_moments(F["b"], c, win)
        rows[(i, lv)] = (F["chi2"], F["n"])
    for nm, m in (("low", low), ("high", high)):
        F = fit(d, t, f, m, win, c, x, False)
        res[f"{r}_{nm}_k0"][i] = F["co"][1]; res[f"{r}_{nm}_k0_error"][i] = np.sqrt(F["C"][1, 1])
        rows[(i, nm)] = (F["chi2"], F["n"])
np.savez("part_" + r + ".npz", **res)
print(r, "files os", no, "ss", ns)
print("selected OS", so.tolist(), "SS", ss.tolist())
for k, v in rows.items(): print(k, "chi2 %.3f rows %d" % v)
print("nonfinite:", [k for k, v in res.items() if not np.all(np.isfinite(v))])
print("time %.1f s" % (time.time() - t0))
