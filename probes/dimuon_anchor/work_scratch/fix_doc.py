import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/measure_anchor.py")
s = p.read_text(encoding="utf-8")
old = """Fit model
  * Gaussian core + linear background for J/psi, psi(2S), Upsilon.
  * Voigt profile + linear background for the Z, whose natural width is not
    negligible; the Voigt fit separates the Gaussian part explicitly.
  * A non-parametric cross-check (sideband-subtracted central width) is always
    reported next to the fit so that a bad fit cannot silently define the
    answer."""
new = """Fit model  (corrected: the code has used a QUADRATIC background since the
linear one was found to bias the Z peak by -0.42%; the docstring had gone stale)
  * Gaussian core + QUADRATIC background for J/psi, psi(2S), Upsilon.
  * Voigt profile + QUADRATIC background for the Z, whose natural width is not
    negligible; the Voigt fit separates the Gaussian part explicitly.
  * A non-parametric cross-check (sideband-subtracted central width, flat
    background from the median of the declared sidebands) is always reported
    next to the fit so that a bad fit cannot silently define the answer."""
assert old in s
s = s.replace(old, new)
s = s.replace("""  * The linear background is a local approximation; residual curvature inflates
    the reported tail fraction.""",
"""  * The quadratic background is a local approximation; any residual curvature
    inflates the reported tail fraction, and the fitted background absorbs part
    of the Breit-Wigner tail for the Z (measured: 2.66e6 of 3.02e6 events).""")
p.write_text(s, encoding="utf-8", newline="\n")
print("docstring corrected")
