import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = p.read_text(encoding="utf-8")
old_start = s.index("    d = load_window(lo, hi, cap=4_000_000)")
old_end = s.index("    ax.set_title(LABEL[region], fontsize=10)")
new = '''    d = load_window(lo, hi, cap=4_000_000)
    edges = np.linspace(lo, hi, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd, _ = np.histogram(d["m"], bins=edges)
    hd = hd.astype(float)
    binw = float(centers[1] - centers[0])

    # The honest comparison is (simulated signal + fitted background) against the
    # RAW data. Normalising both to unit area compares shapes only, which threw
    # the ratio to 1.27/0.59/1.17 purely because signal and background were being
    # scaled against each other.
    fb = fit_data_background(hd, centers, lo, hi)
    if fb is None:
        return None
    bkg, popt = fb
    A, _mu_fit, sig_fit = popt[0], popt[1], popt[2]
    yield_sig = A * sig_fit * np.sqrt(2.0 * np.pi) / binw   # counts in the peak

    zp = load_prior(region)
    sim = FastSimulator(str(CKPT), device="cpu", seed=2024)
    r = sim.dimuon(zp["pt1"], zp["eta1"], zp["phi1"], zp["q1"],
                   zp["pt2"], zp["eta2"], zp["phi2"], zp["q2"])
    ms = dimuon_mass(r["pt1"], r["eta1"], r["phi1"], r["pt2"], r["eta2"], r["phi2"])
    hs, _ = np.histogram(ms, bins=edges)
    hs = hs.astype(float)
    hs_scaled = hs / max(hs.sum(), 1.0) * yield_sig          # match the data yield
    total = hs_scaled + np.asarray(bkg, dtype=float)          # signal + background

    ax.stairs(hd, edges, color=C_DATA, lw=1.9, label="Data")
    ax.stairs(total, edges, color=C_SIM, lw=1.9, ls="--",
              label="Simulator + fitted bkg")
    ax.axvline(m0, ls=":", lw=1.0, color="grey")
'''
s = s[:old_start] + new + s[old_end:]

# ratio panel against the same total
s = s.replace('''    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(yd > 0, ys / np.maximum(yd, 1e-12), np.nan)
        err = ratio * np.sqrt(1.0 / np.maximum(hs, 1.0) + 1.0 / np.maximum(hd_net, 1.0))''',
'''    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hd > 0, total / np.maximum(hd, 1e-12), np.nan)
        err = ratio * np.sqrt(1.0 / np.maximum(hd, 1.0)
                              + 1.0 / np.maximum(hd + 1.0, 1.0))''')
s = s.replace('''    ok = np.isfinite(ratio)
    med = float(np.nanmedian(ratio[ok]))
    ks = float(np.max(np.abs(np.cumsum(np.nan_to_num(ratio, nan=0) * 0 + hd_net / max(nd, 1))
                             - np.cumsum(hs / max(ns, 1)))))''',
'''    ok = np.isfinite(ratio)
    med = float(np.nanmedian(ratio[ok]))
    # Kolmogorov-Smirnov between the raw data and the total prediction
    cd = np.cumsum(hd) / max(hd.sum(), 1.0)
    ct = np.cumsum(total) / max(total.sum(), 1.0)
    ks = float(np.max(np.abs(cd - ct)))''')
# drop the now-unused log-scale / ylim block
import re
s = re.sub(r"    ax\.set_yscale\(\"log\"\)\n(    .*\n)*?    ax\.set_ylim\([^\n]*\n", "", s, count=1)
s = s.replace("    ax.grid(False)\n\n    with np.errstate", "    ax.grid(False)\n\n    with np.errstate")
p.write_text(s, encoding="utf-8", newline="\n")
print("rewritten as sim+bkg vs raw data")
