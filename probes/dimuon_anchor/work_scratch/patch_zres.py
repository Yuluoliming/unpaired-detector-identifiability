import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/z_prior_resolution.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''def smear(h, bin_w, sigma):
    """Convolve a unit-area histogram with a Gaussian of width sigma (same units)."""
    if sigma <= 0:
        return h
    half = int(np.ceil(5.0 * sigma / bin_w))
    k = np.arange(-half, half + 1) * bin_w
    kernel = np.exp(-0.5 * (k / sigma) ** 2)''',
'''def smear(h, bin_w, sig):
    """Convolve a unit-area histogram with a Gaussian of width sig (same units)."""
    if sig <= 0:
        return h
    half = int(np.ceil(5.0 * sig / bin_w))
    k = np.arange(-half, half + 1) * bin_w
    kernel = np.exp(-0.5 * (k / sig) ** 2)''')
s = s.replace(
'''    def model(xx, A, sigma, b0, b1, b2):
        sm = smear(ph_at, bin_w, sigma)
        sm_at = np.interp(xx, centers, sm)
        d = xx - x0
        return A * sm_at + b0 + b1 * d + b2 * d * d''',
'''    def model(xx, A, sig, b0, b1, b2):
        # NOTE: the parameter must NOT be called "sigma" -- curve_fit has a
        # keyword argument of that name and the shadowing produced the opaque
        # error "`sigma` has incorrect shape".
        sm = smear(ph_at, bin_w, sig)
        sm_at = np.interp(xx, centers, sm)
        d = xx - x0
        return A * sm_at + b0 + b1 * d + b2 * d * d''')
s = s.replace(
'''        p0 = [float(y.max()), sig0, float(np.median(y[y < np.percentile(y, 40)])), 0.0, 0.0]''',
'''        # the background level must be a plain percentile: selecting
        # y[y < percentile(y, 40)] can return an EMPTY array, and np.median of
        # an empty slice put NaN into the starting point.
        p0 = [float(y.max()), sig0, float(np.percentile(y, 20)), 0.0, 0.0]''')
s = s.replace("    A, sigma, b0, b1, b2 = popt", "    A, sig_fit, b0, b1, b2 = popt")
s = s.replace("    sig_err = float(np.sqrt(np.diag(pcov))[1])",
              "    sig_err = float(np.sqrt(np.diag(pcov))[1])")
s = s.replace("    sm = smear(ph_at, bin_w, sigma)\n    mu_model",
              "    sm = smear(ph_at, bin_w, sig_fit)\n    mu_model")
s = s.replace("sigma*1000", "sig_fit*1000")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched:", "sig_fit" in s)
