import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/paper_plots.py")
s = p.read_text(encoding="utf-8")

# per-resonance plot windows that do NOT swallow neighbouring resonances
s = s.replace('KEPT = {"jpsi": True, "psi2s": False, "ups1s": False, "z": True}   # True = trained on',
 'KEPT = {"jpsi": True, "psi2s": False, "ups1s": False, "z": True}   # True = trained on\n'
 '# plot windows chosen so that no neighbouring resonance contaminates them:\n'
 '# the Upsilon(1S) window must exclude Upsilon(2S) at 10.02 and Upsilon(3S) at 10.36\n'
 'PLOT_WINDOW = {"jpsi": (2.85, 3.35), "psi2s": (3.45, 3.95), "ups1s": (9.16, 9.76),\n'
 '               "z": (80.0, 102.0)}')

# quadratic background instead of linear
s = s.replace('''        k = max(3, int(0.15 * hd.size))
        b_left = float(np.median(hd[:k]))
        b_right = float(np.median(hd[-k:]))
        bg = np.linspace(b_left, b_right, hd.size)''',
'''        # QUADRATIC background fitted on the outer 20% on both sides. A linear
        # background is not enough: the psi(2S) window sits on the J/psi tail and
        # a straight line absorbed it, giving a ratio of 0.19.
        k = max(4, int(0.20 * hd.size))
        xs = 0.5 * (edges[:-1] + edges[1:]) if edges is not None else None
        sel = np.r_[np.ones(k, bool), np.zeros(hd.size - 2 * k, bool), np.ones(k, bool)]
        coef = np.polyfit(centers[sel], hd[sel], 2)
        bg = np.clip(np.polyval(coef, centers), 0.0, None)''')

s = s.replace('''        f = OUT / f"ratio_data_simulator_{region}_mass.png"
        res = ratio_plot(d["m"], s_["m"], np.linspace(m0 - w, m0 + w, 61),
                         r"$M_{\\mu\\mu}$ [GeV/$c^2$]", f, subtract_bg=True)''',
'''        lo, hi = PLOT_WINDOW[region]
        f = OUT / f"ratio_data_simulator_{region}_mass.png"
        res = ratio_plot(d["m"], s_["m"], np.linspace(lo, hi, 61),
                         r"$M_{\\mu\\mu}$ [GeV/$c^2$]", f, subtract_bg=True)''')

# the sim must also be histogrammed over the same window; build_region already
# returns full arrays so nothing else changes.
p.write_text(s, encoding="utf-8", newline="\n")
print("patched windows + quadratic bg")
