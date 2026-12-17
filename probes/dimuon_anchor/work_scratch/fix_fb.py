import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    fb = fit_data_background(hd, centers, lo, hi)
    hd_net = np.clip(hd - fb[0], 0.0, None) if fb is not None else hd''',
'''    fb = fit_data_background(hd, centers, lo, hi)
    # fit_data_background returns the polynomial evaluated on all bins (an array),
    # not a tuple: subtracting fb[0] would only remove the first bin's value.
    hd_net = np.clip(hd - np.asarray(fb, dtype=float), 0.0, None) \\
        if fb is not None else hd''')
p.write_text(s, encoding="utf-8", newline="\n")
print("fixed fb subtraction")
