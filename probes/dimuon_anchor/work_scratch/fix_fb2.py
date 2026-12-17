import pathlib
# 1) fig: explicit unpack
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    fb = fit_data_background(hd, centers, lo, hi)
    # fit_data_background returns the polynomial evaluated on all bins (an array),
    # not a tuple: subtracting fb[0] would only remove the first bin's value.
    hd_net = np.clip(hd - np.asarray(fb, dtype=float), 0.0, None) \\
        if fb is not None else hd''',
'''    fb = fit_data_background(hd, centers, lo, hi)
    # returns (background_on_bins, popt) or None -- unpack explicitly
    hd_net = hd.copy()
    if fb is not None:
        bkg, _popt = fb
        hd_net = np.clip(hd - np.asarray(bkg, dtype=float), 0.0, None)''')
p.write_text(s, encoding="utf-8", newline="\n")

# 2) docstring was wrong: it returns a tuple
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
t = q.read_text(encoding="utf-8")
t = t.replace('''    """Gaussian + quadratic background fit (same model as measure_anchor.py).

    Returns the background polynomial evaluated on all bins, or None.
    """''',
'''    """Gaussian + quadratic background fit (same model as measure_anchor.py).

    Returns ``(background_on_bins, popt)`` or ``None`` when the window holds too
    few counts. The docstring used to claim a bare array, which made callers
    subtract ``result[0]`` (only the first bin) instead of the whole background.
    """''')
q.write_text(t, encoding="utf-8", newline="\n")
print("both fixed")
