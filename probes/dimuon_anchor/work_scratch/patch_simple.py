import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
s = p.read_text(encoding="utf-8")
a = s.index("def mass_closure_plot(")
b = s.index("def transport_plot(")
new = '''def mass_closure_plot(data_m, sim_m, region, out, n_plot_bins=40):
    """Peak-shape closure in a +/-4 sigma window, normalised to equal area.

    DELIBERATELY SIMPLE. Three earlier versions tried to subtract a fitted
    combinatorial background across a wide window and each failed for a different
    reason (linear background absorbed the J/psi tail; a +/-0.3 GeV Upsilon window
    put the "sidebands" on the peak flanks; clipping out-of-window fine bins
    inflated the edge bins). Inside +/-4 sigma the combinatorial background is
    approximately flat, so a normalised shape comparison is both simpler and more
    defensible. The absolute yield is NOT compared here.
    """
    fine_edges = np.load(HISTS)[f"m_edges_{region}"]
    fine_centers = 0.5 * (fine_edges[:-1] + fine_edges[1:])
    hd_fine = np.histogram(data_m, bins=fine_edges)[0].astype(float)
    lo_w, hi_w = ANCHOR_FIT_WINDOW[region]
    fb = fit_data_background(hd_fine, fine_centers, lo_w, hi_w)
    if fb is None:
        print(f"    !! peak fit failed for {region}")
        return None
    _, popt = fb
    mu, sig = float(popt[1]), float(popt[2])

    lo, hi = mu - 4.0 * sig, mu + 4.0 * sig
    edges = np.linspace(lo, hi, n_plot_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    hd = np.histogram(data_m, bins=edges)[0].astype(float)
    hp = np.histogram(sim_m, bins=edges)[0].astype(float)
    hp_n = hp * (hd.sum() / max(hp.sum(), 1.0))          # equal-area normalisation

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hd > 0, hp_n / np.maximum(hd, 1), np.nan)
        err = np.where(hd > 0, np.sqrt(np.maximum(hp_n, 1)) / np.maximum(hd, 1), np.nan)

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(5.0, 6.75), dpi=400, sharex=True,
        gridspec_kw=dict(height_ratios=[3.4, 1.0], hspace=0.06))
    ax.stairs(hd, edges, color=BLACK, lw=2.0, label="Data")
    ax.stairs(hp_n, edges, color=COL["jpsi"], lw=2.0, ls="--",
              label="Simulator")
    ax.set_ylim(0, float(np.nanmax(hd)) * 1.35)
    ax.set_ylabel("Counts / bin", fontsize=17)
    ax.tick_params(labelsize=12)
    ax.legend(fontsize=11, frameon=True, loc="upper right")
    axr.axhline(1.0, ls="--", lw=1.2, color="grey")
    axr.errorbar(centers, ratio, yerr=err, fmt="o", ms=4.0, lw=1.2,
                 color=COL["jpsi"], capsize=0)
    axr.set_ylim(0.4, 1.6)
    axr.set_yticks([0.6, 0.8, 1.0, 1.2, 1.4])
    axr.set_ylabel("Sim / data", fontsize=15)
    axr.set_xlabel(r"$M_{\\mu\\mu}$ [GeV/$c^2$]", fontsize=17)
    axr.tick_params(labelsize=12)
    ok = np.isfinite(ratio)
    ndf = max(int(ok.sum()) - 1, 1)
    chi2 = float(np.nansum(((ratio[ok] - 1.0) / err[ok]) ** 2))
    axr.text(0.03, 0.06, f"$\\\\chi^2$/ndf = {chi2/ndf:.2f}",
             transform=axr.transAxes, fontsize=10, va="bottom")
    axr.text(0.97, 0.06, r"$\\pm4\\sigma$ window, equal-area",
             transform=axr.transAxes, fontsize=8.5, va="bottom", ha="right",
             style="italic", color="#666666")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    ks = float(np.max(np.abs(np.cumsum(hd) / hd.sum()
                             - np.cumsum(hp_n) / hp_n.sum())))
    return {"chi2_ndf": chi2 / ndf, "n_bins": int(ok.sum()),
            "median_ratio": float(np.nanmedian(ratio[ok])),
            "ks_shape": ks,
            "fitted_sigma_MeV": sig * 1000, "fitted_mu": mu}


'''
s = s[:a] + new + s[b:]
p.write_text(s, encoding="utf-8", newline="\n")
print("deleted bg subtraction; normalised +/-4sigma shape closure")
