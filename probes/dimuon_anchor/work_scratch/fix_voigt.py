import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/anchor_z_fixed.py")
s = p.read_text(encoding="utf-8")
a = s.index("def fit_voigt(")
b = s.index("def main()")
new = '''def fit_voigt(centers, counts, gamma_fixed: float | None):
    """Voigt (+quadratic background) fit.

    When gamma_fixed is given the Lorentzian width is REMOVED from the parameter
    vector instead of being pinned by a zero-width bound: scipy requires the
    lower bound to be strictly below the upper one, and lo == hi raises
    "Each lower bound must be strictly less than each upper bound".
    """
    m = (centers >= FIT_LO) & (centers <= FIT_HI)
    x, y = centers[m], counts[m]
    if y.sum() < 2000:
        return None
    x0 = float(x.mean())
    base = float(np.percentile(y, 20))
    peak = float(max(y.max() - base, 1.0))

    if gamma_fixed is None:
        def model(xx, A, mu, sig, gam, b0, b1, b2):
            d = xx - x0
            return (A * voigt_profile(xx - mu, np.abs(sig), gam / 2.0)
                    + b0 + b1 * d + b2 * d * d)
        p0 = [peak, 91.0, 0.8, GAMMA_PDG, base, 0.0, 0.0]
        lo = [0.0, 88.0, 0.02, 0.2, 0.0, -np.inf, -np.inf]
        hi = [np.inf, 94.0, 3.0, 8.0, np.inf, np.inf, np.inf]
        npar = 7
    else:
        def model(xx, A, mu, sig, b0, b1, b2):
            d = xx - x0
            return (A * voigt_profile(xx - mu, np.abs(sig), gamma_fixed / 2.0)
                    + b0 + b1 * d + b2 * d * d)
        p0 = [peak, 91.0, 0.8, base, 0.0, 0.0]
        lo = [0.0, 88.0, 0.02, 0.0, -np.inf, -np.inf]
        hi = [np.inf, 94.0, 3.0, np.inf, np.inf, np.inf]
        npar = 6
    try:
        popt, pcov = optimize.curve_fit(
            model, x, y, p0=p0, bounds=(lo, hi), maxfev=400000,
            sigma=np.sqrt(np.maximum(y, 1.0)), absolute_sigma=True)
    except Exception as exc:  # noqa: BLE001
        print(f"    fit failed: {exc}")
        return None
    err = np.sqrt(np.diag(pcov))
    chi2 = float(np.sum(((model(x, *popt) - y) / np.sqrt(np.maximum(y, 1.0))) ** 2))
    if gamma_fixed is None:
        A, mu, sig, gam, b0, b1, b2 = popt
        mu_err, sig_err, gam_err = err[1], err[2], err[3]
    else:
        A, mu, sig, b0, b1, b2 = popt
        gam, gam_err = gamma_fixed, 0.0
        mu_err, sig_err = err[1], err[2]
    return {"mu": float(mu), "mu_err": float(mu_err),
            "sigma": float(abs(sig)), "sigma_err": float(sig_err),
            "gamma": float(gam), "gamma_err": float(gam_err),
            "chi2_ndf": chi2 / max(len(x) - npar, 1), "n_counts": float(y.sum())}


'''
s = s[:a] + new + s[b:]
p.write_text(s, encoding="utf-8", newline="\n")
print("rewritten fit_voigt")
