def _z_toy(amp, bkg, seed=20261108, mu=91.19, sigma=1.2, decay=100.0):
    lo, hi, width = af.WINDOWS["z"]
    x = af.bin_centers(lo, hi, width)
    x0 = float(np.mean(x))
    voigt = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH["z"])
    model = amp * voigt(x, mu, sigma) + af.ExponentialBackground(x0)(x, bkg, decay)
    counts = np.random.default_rng(seed).poisson(model).astype(np.float64)
    return counts, mu, sigma


def test_pearson_matches_poisson_at_high_counts():
    """T8a-r V4: at 1e5 counts both estimators agree within 0.1 sigma."""
    counts, mu_true, sigma_true = _z_toy(322.0, 4.6)
    assert 9.0e4 < counts.sum() < 1.1e5
    kw = dict(background="exponential", sigma0=1.0)
    poisson = af.fit_poisson_data(counts, "z", **kw)
    pearson = af.fit_weighted_sim(counts, counts, "z", **kw)
    assert poisson.converged and pearson.converged
    assert pearson.extra["objective"] == "pearson_chi2"
    assert pearson.extra["weight_scale"] == pytest.approx(1.0, abs=5e-2)
    diffs = []
    for i in (1, 2):
        err = float(np.hypot(poisson.errors[i], pearson.errors[i]))
        assert np.isfinite(err) and err > 0.0
        diffs.append(abs(poisson.params[i] - pearson.params[i]) / err)
    # measured with seed 20261108: 0.076 (mu), 0.083 (sigma)
    assert diffs[0] < 0.1 and diffs[1] < 0.1
    assert pearson.params[2] == pytest.approx(sigma_true, rel=0.05)


def test_pearson_removes_low_count_neyman_bias():
    """At 1e4 counts the Neyman width is biased low; Pearson is closer."""
    counts, mu_true, sigma_true = _z_toy(32.2, 0.46)
    assert 8.0e3 < counts.sum() < 1.2e4
    kw = dict(background="exponential", sigma0=1.0)
    pearson = af.fit_weighted_sim(counts, counts, "z", **kw)
    neyman = af.fit_weighted_sim(counts, counts, "z", **kw, statistic="neyman")
    # measured with seed 20261108: pearson 1.105, neyman 0.956 (true 1.2)
    assert abs(pearson.params[2] - sigma_true) < abs(neyman.params[2] - sigma_true)
    assert neyman.params[2] < sigma_true