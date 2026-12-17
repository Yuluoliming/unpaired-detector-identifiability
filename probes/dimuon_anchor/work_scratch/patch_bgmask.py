import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''    idx = np.clip(np.searchsorted(edges, fine_centers, side="right") - 1,
                  0, n_plot_bins - 1)
    bg = np.bincount(idx, weights=bg_fine, minlength=n_plot_bins)''',
'''    # Only fine bins INSIDE the plotting window contribute. Clipping the
    # out-of-window fine centres into the first/last coarse bin (as an earlier
    # version did) dumped the entire out-of-window background into the edge bins
    # and produced the two vertical spikes plus the flat grey plateau.
    inside = (fine_centers >= lo) & (fine_centers <= hi)
    idx = np.searchsorted(edges, fine_centers[inside], side="right") - 1
    idx = np.clip(idx, 0, n_plot_bins - 1)
    bg = np.bincount(idx, weights=bg_fine[inside], minlength=n_plot_bins)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched bg bincount mask")
