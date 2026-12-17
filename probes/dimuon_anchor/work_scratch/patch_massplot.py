import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
s = p.read_text(encoding="utf-8")

s = s.replace(
'PLOT_WINDOW = {"jpsi": (2.85, 3.35), "psi2s": (3.45, 3.95), "ups1s": (9.16, 9.76),\n'
'               "z": (80.0, 102.0)}',
'''# Fit windows and binning are taken from code/measure_anchor.py, i.e. from the
# anchor calibration itself. Estimating a "background" from the outer bins of a
# narrow window is WRONG: for Upsilon(1S) (sigma ~ 0.13 GeV) a +/-0.3 GeV window
# puts those bins on the peak flanks and the subtraction eats the peak. The
# anchor windows are wide enough to contain usable sidebands and are the only
# ones where the background model has been verified (check_fit_consistency: 38/41).
ANCHOR_FIT_WINDOW = {"jpsi": (2.60, 3.55), "psi2s": (3.50, 4.05),
                     "ups1s": (9.10, 9.86)}''')

new_fn = '''
def fit_data_background(counts, centers, lo, hi):
    """Gaussian + quadratic background fit (same model as measure_anchor.py).

    Returns the background polynomial evaluated on all bins, or None.
    """
    from scipy import optimize
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = counts[m].astype(float)
    if y.sum() < 500:
        return None
    x0 = float(np.mean(x))
    base = float(np.median(np.sort(y)[: max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))

    def model(xx, A, mu, sig, b0, b1, b2):
        d = xx - x0
        return A * np.exp(-0.5 * ((xx - mu) / sig) ** 2) + b0 + b1 * d + b2 * d * d

    best = None
    for sig0 in (0.004, 0.02, 0.05, 0.10):
        p0 = [peak, float(x[np.argmax(y)]), sig0, base, 0.0, 0.0]
        bnd = ([0.0, lo, 1e-4, 0.0, -np.inf, -np.inf],
               [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
        try:
            popt, _ = optimize.curve_fit(model, x, y, p0=p0, bounds=bnd, maxfev=200000)
        except Exception:
            continue
        resid = float(((model(x, *popt) - y) ** 2).sum())
        if best is None or resid < best[0]:
            best = (resid, popt)
    if best is None:
        return None
    popt = best[1]
    b0, b1, b2 = popt[3], popt[4], popt[5]
    d = centers - x0
    return np.clip(b0 + b1 * d + b2 * d * d, 0.0, None), popt


def mass_closure_plot(data_m, sim_m, region, out):
    edges = np.load(HISTS)[f"m_edges_{region}"]
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd = np.histogram(data_m, bins=edges)[0].astype(float)
    hp = np.histogram(sim_m, bins=edges)[0].astype(float)
    lo, hi = ANCHOR_FIT_WINDOW[region]
    fb = fit_data_background(hd, centers, lo, hi)
    if fb is None:
        print(f"    !! background fit failed for {region}")
        return None
    bg, popt = fb
    hd_sig = np.clip(hd - bg, 0.0, None)
    band = (centers >= lo) & (centers <= hi)

    # normalise the signal-only simulation to the data signal inside the fit window
    scale = hd_sig[band].sum() / max(hp[band].sum(), 1.0)
    hp_n = hp * scale
    hp_plot = hp_n + bg

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hd_sig > 0, hp_n / np.maximum(hd_sig, 1), np.nan)
        err = np.where(hd_sig > 0,
                       np.sqrt(np.maximum(hp_n, 1)) / np.maximum(hd_sig, 1), np.nan)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(5.0, 6.75), dpi=400, sharex=True,
        gridspec_kw=dict(height_ratios=[3.4, 1.0], hspace=0.06))
    ax.stairs(hd, edges, color=BLACK, lw=2.0, label="Data")
    ax.stairs(bg, edges, color="grey", lw=1.0, ls=":", fill=True, alpha=0.30,
              label="Fitted background")
    ax.stairs(hp_plot, edges, color=COL["jpsi"], lw=2.0, ls="--",
              label="Simulator (bkg-matched)")
    peakmax = float(np.nanmax(hd[band]))
    ax.set_ylim(0.5 * float(np.nanmedian(bg[band])), peakmax * 1.6)
    ax.set_yscale("log")
    ax.set_ylabel("Counts / bin", fontsize=17)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=10, frameon=True, loc="upper right")
    axr.axhline(1.0, ls="--", lw=1.2, color="grey")
    inband = band & np.isfinite(ratio)
    axr.errorbar(centers[inband], ratio[inband], yerr=err[inband], fmt="o",
                 ms=3.0, lw=1.1, color=COL["jpsi"], capsize=0)
    axr.set_ylim(0.4, 1.6)
    axr.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axr.set_ylabel("Sim / data", fontsize=15)
    axr.set_xlabel(r"$M_{\\mu\\mu}$ [GeV/$c^2$]", fontsize=17)
    axr.tick_params(labelsize=12)
    ndf = max(int(inband.sum()) - 1, 1)
    chi2 = float(np.nansum(((ratio[inband] - 1.0) / err[inband]) ** 2))
    axr.text(0.03, 0.06, f"$\\\\chi^2$/ndf = {chi2/ndf:.2f}",
             transform=axr.transAxes, fontsize=10, va="bottom")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"chi2_ndf": chi2 / ndf, "n_bins": int(inband.sum()),
            "median_ratio": float(np.nanmedian(ratio[inband])),
            "fitted_sigma_MeV": float(popt[2]) * 1000,
            "fitted_mu": float(popt[1])}
'''
s = s.replace("def transport_plot(", new_fn + "\n\ndef transport_plot(")

s = s.replace(
'''        lo, hi = PLOT_WINDOW[region]
        f = OUT / f"ratio_data_simulator_{region}_mass.png"
        res = ratio_plot(d["m"], s_["m"], np.linspace(lo, hi, 61),
                         r"$M_{\\mu\\mu}$ [GeV/$c^2$]", f, subtract_bg=True)''',
'''        f = OUT / f"ratio_data_simulator_{region}_mass.png"
        res = mass_closure_plot(d["m"], s_["m"], region, f)
        if res is None:
            continue''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: fitted-background mass closure")
