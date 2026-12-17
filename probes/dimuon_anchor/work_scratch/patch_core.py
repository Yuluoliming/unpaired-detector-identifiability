import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(hd_sig > 0, hp_n / np.maximum(hd_sig, 1), np.nan)
        err = np.where(hd_sig > 0,
                       np.sqrt(np.maximum(hp_n, 1)) / np.maximum(hd_sig, 1), np.nan)''',
'''    # The ratio panel is restricted to the CORE region |m - mu| <= 4 sigma of the
    # fitted peak. Outside it the data is background-dominated and, more
    # importantly, the model's tails are only prior-limited (see DELIVERABLES 3),
    # so a tail-bin ratio would measure the prior, not the model. Reporting the
    # median over the whole window mixed ~40 tail bins with ~20 core bins and
    # made the J/psi number read 0.80 while the core agreed.
    mu_f, sig_f = float(popt[1]), float(popt[2])
    core = np.abs(centers - mu_f) <= 4.0 * sig_f
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(core & (hd_sig > 0), hp_n / np.maximum(hd_sig, 1), np.nan)
        err = np.where(core & (hd_sig > 0),
                       np.sqrt(np.maximum(hp_n, 1)) / np.maximum(hd_sig, 1), np.nan)''')
s = s.replace('    inband = band & np.isfinite(ratio)',
              '    inband = core & np.isfinite(ratio)')
s = s.replace(
'''    axr.text(0.03, 0.06, f"$\\\\chi^2$/ndf = {chi2/ndf:.2f}",
             transform=axr.transAxes, fontsize=10, va="bottom")''',
'''    axr.text(0.03, 0.06, f"$\\\\chi^2$/ndf = {chi2/ndf:.2f}  (core, "
                         f"$|m-\\\\mu|<4\\\\sigma$)",
             transform=axr.transAxes, fontsize=9, va="bottom")
    axr.text(0.03, 0.86, "tails are prior-limited, not fitted",
             transform=axr.transAxes, fontsize=8, va="top", style="italic",
             color="#666666")''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: core-only ratio panel")
