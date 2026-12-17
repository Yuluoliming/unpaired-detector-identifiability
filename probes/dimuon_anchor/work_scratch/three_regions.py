import pathlib
q = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
s = q.read_text(encoding="utf-8")
s = s.replace('REGIONS = ("jpsi", "z", "ups1s")', 'REGIONS = ("jpsi", "psi2s", "ups1s")')
s = s.replace('LABEL = {"jpsi": r"$J/\\psi$   trained", "z": r"$Z$   trained",\n         "ups1s": r"$\\Upsilon(1S)$   HELD OUT"}',
'LABEL = {"jpsi": r"$J/\\psi$   trained", "psi2s": r"$\\psi(2S)$   HELD OUT",\n'
'         "ups1s": r"$\\Upsilon(1S)$   HELD OUT"}')
s = s.replace('        st = one_panel(ax, axr, sim, reg,\n                       truth=("prior" if reg == "z" else "data"))',
              '        st = one_panel(ax, axr, sim, reg, truth="data")')
s = s.replace('RESONANCES_MASS = {"jpsi": 3.0969, "z": 91.1876, "ups1s": 9.4603}',
              'RESONANCES_MASS = {"jpsi": 3.0969, "psi2s": 3.6861, "ups1s": 9.4603}')
# document the Z exclusion in the module docstring
s = s.replace('''"""Mass-response figure for J/psi, Z and Upsilon(1S) in one layout.''',
'''"""Mass-response figure for J/psi, psi(2S) and Upsilon(1S) in one layout.

The Z is deliberately absent. Its quadratic background absorbs 2.66e6 of the
3.02e6 events in the window, so a fitted background cannot separate signal from
background and any "simulator + fitted bkg" curve for the Z is an artefact of
that fit, not a test. The Z is excluded from the anchor table for exactly the
same reason; its dedicated figure is the free-gamma vs fixed-gamma comparison.''')
q.write_text(s, encoding="utf-8", newline="\n")
print("switched to jpsi/psi2s/ups1s")
