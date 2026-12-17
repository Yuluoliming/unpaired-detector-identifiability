"""Define the shape window from the FITTED anchor width, not from raw moments.

The raw-moment estimate of the core width is biased wide whenever a flat background
is present: the background inflates the first estimate, the +-3 sigma window becomes
too wide, and more background is admitted. Measured on cell (0,2): raw-moment sigma
37.1 MeV against the anchor fit's 23.4 MeV, a 58% bias, and the shape loss then
dragged the model to a width five times too large.

The fix is to take mu and sigma from the anchor fit (which handles the background
explicitly) and compute only the SKEW and KURTOSIS inside that fitted window.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_shape_loss.py")
s = p.read_text(encoding="utf-8")

old = s[s.index("def cell_moments("):s.index("def load_moment_targets(")]
new = '''def cell_moments(counts, edges, sigma_fit, mu_fit, n_sig=3.0):
    """Skewness and excess kurtosis inside the FITTED core window.

    The window comes from the anchor fit, which models the background; estimating
    it from raw moments is biased wide (37.1 vs 23.4 MeV on one cell) because the
    background inflates the first scale estimate.
    """
    c = counts.astype(float)
    centres = 0.5 * (edges[:-1] + edges[1:])
    lo, hi = edges[0], edges[-1]
    outer = (centres < lo + 0.25 * (hi - lo)) | (centres > hi - 0.25 * (hi - lo))
    if outer.sum() < 10:
        return None
    bg = np.polyval(np.polyfit(centres[outer], c[outer], 2), centres)
    sig = c - bg                     # negative bins are legitimate
    core = np.abs(centres - mu_fit) < n_sig * sigma_fit
    if core.sum() < 20:
        return None
    w = sig[core]
    z = (centres[core] - mu_fit) / sigma_fit
    sw = w.sum()
    if not np.isfinite(sw) or abs(sw) < 50:
        return None
    m1 = float(np.sum(z * w) / sw)
    m2 = float(np.sum((z - m1) ** 2 * w) / sw)
    if m2 <= 0:
        return None
    m3 = float(np.sum((z - m1) ** 3 * w) / sw)
    m4 = float(np.sum((z - m1) ** 4 * w) / sw)
    return {"mu": float(mu_fit), "sigma": float(sigma_fit),
            "skew": m3 / m2 ** 1.5, "kurt": m4 / m2 ** 2 - 3.0}


'''
s = s.replace(old, new, 1)

# the loader now needs the fitted values, which load_shape_targets already carries
old2 = s[s.index("def load_moment_targets("):s.index("def batch_moments(")]
new2 = '''def load_moment_targets():
    """Shape targets keyed by (region, ieta, ipt), windowed on the anchor fit."""
    z = np.load(HISTS)
    shaped = load_shape_targets()          # {(region, ie, ip): {sigma, mu, ...}}
    out = {}
    for (region, ie, ip), t in shaped.items():
        key = f"h_{region}"
        if key not in z:
            continue
        r = cell_moments(z[key][:, ie, ip], z[f"m_edges_{region}"],
                         t["sigma"], t["mu"])
        if r:
            out[(region, ie, ip)] = r
    return out


'''
s = s.replace(old2, new2, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("shape window now comes from the fitted anchor width")
