import numpy as np, json, glob
np.set_printoptions(linewidth=250, precision=2, suppress=True)
P = "probes/2026-11-22_g3_fit_sandbox/parts3/"
d = json.load(open("studies/FSH2/S3_fisher.json"))["data_counts"]
print("J/psi data signal pairs per cell (FSH2 data_counts.J_N2):", [int(round(x)) for x in d["J_N2"]], "sum", int(sum(d["J_N2"])))
s = json.load(open("studies/FSH2/S2_J.json"))
print("S2_J cells:", s["cells"], " weight_cell_range:", str(s["weight_cell_range"])[:300])
c = np.load(P + "config_K.npz", allow_pickle=True)
ej = c["expect_J"].reshape(12, 12)
print("sandbox 3: expected J/psi pseudo-data pairs per cell (sum over phi bins):", ej.sum(1).round(0), "sum %.0f" % ej.sum(), " used bins per cell:", c["used_J"].reshape(12, 12).sum(1))
K = np.concatenate([np.load(f)["chi2"] for r in json.load(open(P + "runs.json")) if r.startswith("K_") and r != "K_kappa5" for f in sorted(glob.glob(P + "pe_%s_[0-9]*.npz" % r))])
sig = np.sqrt(np.diag(c["V_tot"]))
for r in ("K_oof_a", "K_oof_d"):
    zs = [np.load(f) for f in sorted(glob.glob(P + "pe_%s_[0-9]*.npz" % r))]
    chi = np.concatenate([z["chi2"] for z in zs]); th = np.concatenate([z["theta_hat"] for z in zs])
    p = np.array([(1 + (K >= v).sum()) / (len(K) + 1) for v in chi])
    print(r, "n", len(chi), "ref", len(K), "median p %.3f" % np.median(p), "frac p<0.05 %.2f" % (p < 0.05).mean(), "mean shift", th.mean(0) / sig)
