import pathlib, ast
# --- Fig 2: disambiguate the two quantities ---
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/anchor_z_fixed.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''    note(ax, "the free-$\\\\gamma$ fit drifts 20% below the PDG width\\n"
             "and under-predicts the observed FWHM (3.18 vs 4.48 GeV)",'''
new = '''    note(ax, "free-$\\\\gamma$ fit: $\\\\Gamma=2.00$ GeV (20% below PDG 2.50),\\n"
             "giving $\\\\sigma_Z=828$ MeV; fixed-$\\\\Gamma$ fit: $\\\\sigma_Z=1477$ MeV.\\n"
             "The two differ by 44% because the width is degenerate\\n"
             "with the assumed line shape.",'''
assert old in s, "fig2 annotation not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s); print("  Fig 2 annotation disambiguated")

# --- Fig 3: training set is J/psi only ---
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''            "training set = $J/\\\\psi$ + $Z$; held-out regions blocked by "
            "enforce_hygiene()",'''
new = '''            "training set = $J/\\\\psi$ only (the $Z$ contributes no usable bin); "
            "held-out regions blocked by enforce_hygiene()",'''
assert old in s, "fig3 annotation not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s); print("  Fig 3 training-set annotation corrected")

# --- Fig 4: remove the withdrawn S/B claim ---
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_mass_response.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''    axz.text(0.5, 0.30,
             "$S/B=0.03$ at $\\\\pm1\\\\sigma$\\n"
             "signal and background\\n"
             "cannot be separated, so a\\n"
             "sim/data ratio measures the fit",'''
new = '''    axz.text(0.5, 0.30,
             "no continuum template of\\n"
             "sufficient quality for a\\n"
             "ratio panel here",'''
assert old in s, "fig4 annotation not found"
s = s.replace(old, new, 1)
s = s.replace('''    # The Z has no meaningful ratio panel: measured S/B is 0.03-0.13 and three
    # estimators (data-truth, fitted background, sideband subtraction) all fail.''',
'''    # No ratio panel for the Z: the Drell-Yan continuum template available here is
    # not good enough (LO, chi2/ndf in the hundreds), so a ratio would measure the
    # template rather than the response.''')
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s); print("  Fig 4 S/B claim removed")
