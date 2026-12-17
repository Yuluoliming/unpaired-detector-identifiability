import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = p.read_text(encoding="utf-8")

s = s.replace('REGIONS = ("jpsi", "psi2s", "ups1s")',
              'REGIONS = ("jpsi", "psi2s", "ups1s", "z")')
s = s.replace('LABEL = {"jpsi": r"$J/\\psi$   trained", "psi2s": r"$\\psi(2S)$   HELD OUT",\n'
              '         "ups1s": r"$\\Upsilon(1S)$   HELD OUT"}',
              'LABEL = {"jpsi": r"$J/\\psi$   trained", "psi2s": r"$\\psi(2S)$   HELD OUT",\n'
              '         "ups1s": r"$\\Upsilon(1S)$   HELD OUT",\n'
              '         "z": r"$Z$   no ratio panel (see note)"}')
s = s.replace('WINDOW = {"jpsi": (2.85, 3.35), "z": (75.0, 108.0), "ups1s": (9.10, 9.86)}',
              'WINDOW = {"jpsi": (2.85, 3.35), "psi2s": (3.50, 4.05), "z": (86.0, 96.0),\n'
              '          "ups1s": (9.10, 9.86)}')
s = s.replace('RESONANCES_MASS = {"jpsi": 3.0969, "psi2s": 3.6861, "ups1s": 9.4603}',
              'RESONANCES_MASS = {"jpsi": 3.0969, "psi2s": 3.6861, "ups1s": 9.4603,\n'
              '                   "z": 91.1876}')

# the Z panel: truth must come from the generator (FSR is physics), and no ratio
s = s.replace('''        st = one_panel(ax, axr, sim, reg, truth="data")''',
'''        if reg == "z":
            st = one_panel(ax, axr, sim, reg, truth="prior")
        else:
            st = one_panel(ax, axr, sim, reg, truth="data")''')

s = s.replace('''    fig = plt.figure(figsize=(11.0, 5.0))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[2.7, 1.0], hspace=0.08,
                  wspace=0.24)''',
'''    fig = plt.figure(figsize=(14.0, 5.0))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[2.7, 1.0], hspace=0.08,
                  wspace=0.30)''')

# after the loop, blank the Z ratio panel with the honest note
s = s.replace('''    out = OUT / "mass_response_three_regions.png"''',
'''    # The Z has no meaningful ratio panel: measured S/B is 0.03-0.13 and three
    # estimators (data-truth, fitted background, sideband subtraction) all fail.
    axz = fig.axes[1 + 2 * (len(REGIONS) - 1)]
    axz.clear()
    axz.set_yticks([]); axz.set_xticks([])
    axz.text(0.5, 0.55, "ratio panel not shown for the $Z$",
             ha="center", va="center", fontsize=9, weight="bold")
    axz.text(0.5, 0.22,
             "$S/B = 0.03$ at $\\pm1\\sigma$ (0.13 at $\\pm6\\sigma$):\\n"
             "signal and background cannot be separated,\\n"
             "so a sim/data ratio measures the fit",
             ha="center", va="center", fontsize=7.5, style="italic", color=C["muted"])
    axz.set_xlabel("")
    out = OUT / "mass_response_three_regions.png"''')
p.write_text(s, encoding="utf-8", newline="\n")
print("Z panel added to fig 4 without a ratio")
