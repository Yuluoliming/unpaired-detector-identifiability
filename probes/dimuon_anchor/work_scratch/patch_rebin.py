import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
s = p.read_text(encoding="utf-8")
old_start = s.index("def mass_closure_plot(")
old_end = s.index("def transport_plot(")
new = '''def mass_closure_plot(data_m, sim_m, region, out, n_plot_bins=60):
    """Data vs simulator closure with a fitted background.

    The background is fitted on the anchor's FINE binning (the estimator that was
    verified to reproduce the anchor table) and then integrated onto the COARSE
    binning used for the plot. Plotting the fine binning directly (2100 bins per
    GeV) turned the ratio panel into a solid band of statistical noise -- the
    reference OTUS plots use a few tens of bins.
    """
    fine_edges = np.load(HISTS)[f"m_edges_{region}"]
    fine_centers = 0.5 * (fine_edges[:-1] + fine_edges[1:])
    hd_fine = np.histogram(data_m, bins=fine_edges)[0].astype(float)
    lo, hi = ANCHOR_FIT_WINDOW[region]
    fb = fit_data_background(hd_fine, fine_centers, lo, hi)
    if fb is None:
        print(f"    !! background fit failed for {region}")
        return None
    bg_fine, popt = fb

    edges = np.linspace(lo, hi, n_plot_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd = np.histogram(data_m, bins=edges)[0].astype(float)
    hp = np.histogram(sim_m, bins=edges)[0].astype(float)
    # integrate the fitted background onto the coarse bins
    idx = np.clip(np.searchsorted(edges, fine_centers, side="right") - 1,
                  0, n_plot_bins - 1)
    bg = np.bincount(idx, weights=bg_fine, minlength=n_plot_bins)

    hd_sig = np.clip(hd - bg, 0.0, None)
    scale = hd_sig.sum() / max(hp.sum(), 1.0)
    hp_n = hp * scale
    hp_plot = hp_n + bg

    mu_f, sig_f = float(popt[1]), float(popt[2])
    core = np.abs(centers - mu_f) <= 4.0 * sig_f
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(core & (hd_sig > 0), hp_n / np.maximum(hd_sig, 1), np.nan)
        err = np.where(core & (hd_sig > 0),
                       np.sqrt(np.maximum(hp_n, 1)) / np.maximum(hd_sig, 1), np.nan)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(5.0, 6.75), dpi=400, sharex=True,
        gridspec_kw=dict(height_ratios=[3.4, 1.0], hspace=0.06))
    ax.stairs(hd, edges, color=BLACK, lw=2.0, label="Data")
    ax.stairs(bg, edges, color="grey", lw=1.0, ls=":", fill=True, alpha=0.30,
              label="Fitted background")
    ax.stairs(hp_plot, edges, color=COL["jpsi"], lw=2.0, ls="--",
              label="Simulator (bkg-matched)")
    peakmax = float(np.nanmax(hd))
    ax.set_ylim(max(1.0, float(np.nanmedian(bg)) * 0.3), peakmax * 1.6)
    ax.set_yscale("log")
    ax.set_ylabel("Counts / bin", fontsize=17)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=10, frameon=True, loc="upper right")
    axr.axhline(1.0, ls="--", lw=1.2, color="grey")
    axr.errorbar(centers[core], ratio[core], yerr=err[core], fmt="o", ms=4.0,
                 lw=1.2, color=COL["jpsi"], capsize=0)
    axr.set_ylim(0.4, 1.6)
    axr.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axr.set_ylabel("Sim / data", fontsize=15)
    axr.set_xlabel(r"$M_{\\mu\\mu}$ [GeV/$c^2$]", fontsize=17)
    axr.tick_params(labelsize=12)
    ndf = max(int(core.sum()) - 1, 1)
    chi2 = float(np.nansum(((ratio[core] - 1.0) / err[core]) ** 2))
    axr.text(0.03, 0.06, f"$\\\\chi^2$/ndf = {chi2/ndf:.2f}   (core)",
             transform=axr.transAxes, fontsize=10, va="bottom")
    axr.text(0.97, 0.06, "tails: prior-limited", transform=axr.transAxes,
             fontsize=8.5, va="bottom", ha="right", style="italic",
             color="#666666")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return {"chi2_ndf": chi2 / ndf, "n_bins": int(core.sum()),
            "median_ratio": float(np.nanmedian(ratio[core])),
            "fitted_sigma_MeV": float(popt[2]) * 1000,
            "fitted_mu": float(popt[1])}


'''
s = s[:old_start] + new + s[old_end:]
p.write_text(s, encoding="utf-8", newline="\n")
print("rewritten mass_closure_plot with coarse binning")
