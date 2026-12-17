import os, sys, json, hashlib
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import horev as H

out = {}
# 1 inputs
meta = json.load(open(os.path.join(H.HERE, "payload", "inputs_sha256.json")))
bad = 0
for e in meta["inputs"]:
    h = hashlib.sha256(open(os.path.join(H.INP, e["file"]), "rb").read()).hexdigest()
    bad += h != e["sha256"]
maxdev = 0.0
finite = True
nchk = 0
for l in ["Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z"]:
    t = H._templ(l)
    for v in t["variants"]:
        finite &= bool(np.isfinite(t[v]).all())
shape_ok = H._data("ni:Jpsi_os").shape == (20, 14, 160) and H._data("gi:Ups_os_glob").shape == (20, 14, 100)
for cid, (region, osk, ssk, ref, variants) in H.CONFIGS.items():
    for c in H.REGIONS[region]["cells"]:
        for v in variants:
            h2, w2 = H.raw_hists(region, c, v)
            T, T2 = H.build_templates(h2, w2)
            maxdev = max(maxdev, np.abs(T.sum(axis=1) - 1).max()); nchk += 1
out[1] = "sha mismatches %d, shapes ok %s, finite %s, max |sum T - 1| %.2e (%d)" % (bad, shape_ok, finite, maxdev, nchk)

# 2 identity
m2 = 0
for region, line, c, v in [("Jpsi", "Jpsi", 2, "N"), ("psi2S", "psi2S", 3, "N"), ("Ups", "Y1S", 2, "N"), ("Z", "Z", 4, "N")]:
    de, fe, cc, x = H.geometry(region)
    h2, w2 = H.raw_hists(region, c, v)
    T, T2 = H.build_templates(h2, w2)
    t0 = T[0]
    a = H.morph(t0, H.POLES[line], 0.0, 1.0, de, fe)
    b = H.rebin(t0)
    m2 = max(m2, np.abs(a - b).max() / b.max())
out[2] = "max rel diff %.2e" % m2

# 3 area and shift
m3 = 0; s3 = 0
for region, line in [("Jpsi", "Jpsi"), ("Z", "Z")]:
    de, fe, cc, x = H.geometry(region)
    j = int(np.searchsorted(fe, H.POLES[line]))
    fh = np.zeros(len(fe) - 1); fh[j] = 1.0
    pos = 0.5 * (fe[j] + fe[j + 1])
    r = H.morph(fh, H.POLES[line], 1e-3, 1.0, de, fe)
    com = (r * cc).sum() / r.sum()
    m3 = max(m3, abs(com - (pos + 1e-3 * pos)) / (de[1] - de[0]))   # in data bin widths
    s3 = max(s3, abs(r.sum() - 1))
out[3] = "max |shift err| %.3f data bins (limit 1), |sum-1| %.1e" % (m3, s3)

# 4 normal eq, 5 bookkeeping
m4 = 0; m5 = 0; neq = True
for region, c in [("Jpsi", 2), ("Ups", 2), ("Z", 4), ("psi2S", 8)]:
    cid = {"Jpsi": "A1", "Ups": "A4", "Z": "A3", "psi2S": "A2"}[region]
    de, fe, cc, x = H.geometry(region)
    lines = H.REGIONS[region]["lines"]; poles = [H.POLES[l] for l in lines]; L = len(lines)
    os3, ss3, OS, SS = H.prep_cell(cid, c)
    h2, w2 = H.raw_hists(region, c, "N")
    T, T2 = H.build_templates(h2, w2)
    tm = H.morph_all(T, poles, 0, 1, de, fe)
    var = np.maximum(OS, 1.0)
    p, mu = H.solve(OS, SS, tm, var, x)
    cols = np.vstack([tm, SS[None], (SS * x)[None]])
    sw = 1 / np.sqrt(var); A = (cols * sw).T; y = OS * sw
    m4 = max(m4, np.abs(A.T @ (y - A @ p)).max() / np.abs(A.T @ y).max())
    f = H.fit_fixed(OS, SS, T, T2, poles, de, fe, x)
    mu2 = cols.T @ f["p"]
    m5 = max(m5, np.abs(mu2 - f["mu"]).max() / np.abs(mu2).max(), abs(((OS - mu2) ** 2 / f["var_out"]).sum() - f["chi2"]) / f["chi2"])
    # var differs from the variance used in last solve: recompute first-pass v
    p1, mu1 = H.solve(OS, SS, tm, np.maximum(OS, 1.0), x)
    k = p1[L] + p1[L + 1] * x
    v1 = np.maximum(mu1, 1.0) + k ** 2 * SS + (p1[:L, None] ** 2 * T2).sum(axis=0)
    neq &= not np.allclose(v1, f["var_out"], rtol=1e-12)
out[4] = "max %.2e" % m4
out[5] = "max rel recompute diff %.2e; var_out differs from last-solve variance: %s" % (m5, neq)

# 6 noise-free recovery
res6 = []
for cid, region, c in [("A1", "Jpsi", 3), ("A3", "Z", 8), ("A4", "Ups", 3), ("A2", "psi2S", 3)]:
    de, fe, cc, x = H.geometry(region)
    lines = H.REGIONS[region]["lines"]; poles = [H.POLES[l] for l in lines]; L = len(lines)
    os3, ss3, OS, SS = H.prep_cell(cid, c)
    v = "N"
    fw = None
    if cid == "A4":
        fw, _ = H.pt_weights(region, c, "N", OS, SS, os3, ss3)
    h2, w2 = H.raw_hists(region, c, v)
    T, T2 = H.build_templates(h2, w2, fw)
    f = H.fit_fixed(OS, SS, T, T2, poles, de, fe, x)
    for d0, s0 in [(5, 1.03), (-8, 0.97), (3, 1.01)]:
        tm = H.morph_all(T, poles, d0 * 1e-4, s0, de, fe)
        OSp = (f["p"][:L, None] * tm).sum(axis=0) + (f["p"][L] + f["p"][L + 1] * x) * SS
        cl = H.closure(OSp, SS, T, T2, poles, de, fe, x)
        res6.append((cid, c, int(OS.sum()), d0, s0, cl["delta1e4"] - d0, cl["s"] - s0, cl["chi2"], cl["err_delta1e4"], cl["err_s"]))
out[6] = res6
for r in res6:
    print("check6", r)

# 8 weights
m8 = 0; zero8 = True
for cid in ["A4", "B3"]:
    region, osk, ssk, ref, variants = H.CONFIGS[cid]
    for c in H.REGIONS[region]["cells"]:
        os3, ss3, OS, SS = H.prep_cell(cid, c)
        fw, last = H.pt_weights(region, c, ref, OS, SS, os3, ss3)
        h2, _ = H.raw_hists(region, c, ref)
        for li, (sig, mod) in last.items():
            pos = mod > 0
            m8 = max(m8, np.abs(fw[li][pos] * mod[pos] - sig[pos] / sig.sum() * mod.sum()).max() / max(1e-300, np.abs(sig[pos] / sig.sum() * mod.sum()).max()))
            zero8 &= bool((fw[li][~pos] == 0).all())
out[8] = "max rel %.2e, zeros ok %s" % (m8, zero8)
json.dump({str(k): v for k, v in out.items()}, open("checks_partial.json", "w"), default=str, indent=1)
print(out)
