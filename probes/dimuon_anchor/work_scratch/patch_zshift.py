import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/z_prior_resolution.py")
s = p.read_text(encoding="utf-8")
# add a SHIFT parameter: without it the width absorbs any peak-position mismatch
s = s.replace(
'''    def model(xx, A, sig, b0, b1, b2):
        # NOTE: the parameter must NOT be called "sigma" -- curve_fit has a
        # keyword argument of that name and the shadowing produced the opaque
        # error "`sigma` has incorrect shape".
        sm = smear(ph_at, bin_w, sig)
        sm_at = np.interp(xx, centers, sm)
        d = xx - x0
        return A * sm_at + b0 + b1 * d + b2 * d * d''',
'''    def model(xx, A, sig, shift, b0, b1, b2):
        # NOTE 1: the width parameter must NOT be called "sigma" -- curve_fit has
        # a keyword argument of that name.
        # NOTE 2: `shift` is NOT optional. The data peak sits ~200 MeV below the
        # Pythia peak; without a shift parameter that difference is absorbed into
        # the width, which is exactly what produced the first (wrong) answer of
        # sigma = 1336 MeV instead of ~800. This is the same failure as the
        # earlier "every degree of freedom omitted from the fit gets squandered".
        sm = smear(ph_at, bin_w, sig)
        sm_at = np.interp(xx - shift, centers, sm)
        d = xx - x0
        return A * sm_at + b0 + b1 * d + b2 * d * d''')
s = s.replace(
'''        p0 = [float(y.max()), sig0, float(np.percentile(y, 20)), 0.0, 0.0]
        lo = [0.0, 1e-3, 0.0, -np.inf, -np.inf]
        hi = [np.inf, 4.0, np.inf, np.inf, np.inf]''',
'''        p0 = [float(y.max()), sig0, 0.0, float(np.percentile(y, 20)), 0.0, 0.0]
        lo = [0.0, 1e-3, -3.0, 0.0, -np.inf, -np.inf]
        hi = [np.inf, 4.0, 3.0, np.inf, np.inf, np.inf]''')
s = s.replace("    A, sig_fit, b0, b1, b2 = popt", "    A, sig_fit, shift_fit, b0, b1, b2 = popt")
s = s.replace("    sig_err = float(np.sqrt(np.diag(pcov))[1])",
              "    sig_err = float(np.sqrt(np.diag(pcov))[1])\n"
              "    shift_err = float(np.sqrt(np.diag(pcov))[2])")
s = s.replace("    ndf = max(sel.sum() - 5, 1)", "    ndf = max(sel.sum() - 6, 1)")
s = s.replace('''    sm = smear(ph_at, bin_w, sig_fit)
    mu_model = float(centers[np.argmax(sm)])''',
'''    sm = smear(ph_at, bin_w, sig_fit)
    mu_model = float(centers[np.argmax(sm)] + shift_fit)''')
s = s.replace('''    print(f"  chi2/ndf = {chi2/ndf:.2f}  (ndf={ndf})")''',
'''    print(f"  fitted shift           = {shift_fit*1000:+7.1f} +- {shift_err*1000:.1f} MeV")
    print(f"  chi2/ndf = {chi2/ndf:.2f}  (ndf={ndf})")''')
s = s.replace('''               if abs(sigma * 1000 / REF_SIGMA_MEV - 1) <= 0.10 else''',
              '''               if abs(sig_fit * 1000 / REF_SIGMA_MEV - 1) <= 0.10 else''')
s = s.replace('''        "fitted_sigma_err_MeV": sig_err * 1000,''',
'''        "fitted_sigma_err_MeV": sig_err * 1000,
        "fitted_shift_MeV": shift_fit * 1000,
        "fitted_shift_err_MeV": shift_err * 1000,''')
s = s.replace('''        "ratio": sigma * 1000 / REF_SIGMA_MEV,''',
              '''        "ratio": sig_fit * 1000 / REF_SIGMA_MEV,''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: added shift parameter")
