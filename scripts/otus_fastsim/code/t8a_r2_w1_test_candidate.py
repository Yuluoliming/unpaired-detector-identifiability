# W1 candidate implementation of test_pearson_matches_poisson_at_high_counts (NOT committed:
# the pre-registered 20-seed mean criterion fails, mean |dsigma| = 0.107 sigma > 0.1 sigma).
# Saved for the record; the repo test file stays at commit 67fa904.

def test_pearson_matches_poisson_at_high_counts():
    """T8a-r2 W1: at 1e5 counts the 20-seed mean of |dmu|, |dsigma| is < 0.1 sigma.

    T8a-r used a single toy (seed 20261108). The decision memo accepted the
    estimator but asked for an average over 20 seeds (20261109..20261128) so the
    test is not decided by one statistical fluctuation; the maximum is reported
    with print for the record.
    """
    dmu = []
    dsigma = []
    kw = dict(background="exponential", sigma0=1.0)
    for seed in range(20261109, 20261129):
        counts, mu_true, sigma_true = _z_toy(322.0, 4.6, seed=seed)
        assert 8.5e4 < counts.sum() < 1.15e5
        poisson = af.fit_poisson_data(counts, "z", **kw)
        pearson = af.fit_weighted_sim(counts, counts, "z", **kw)
        assert poisson.converged and pearson.converged
        assert pearson.extra["objective"] == "pearson_chi2"
        assert pearson.extra["weight_scale"] == pytest.approx(1.0, abs=5e-2)
        for bucket, i in ((dmu, 1), (dsigma, 2)):
            err = float(np.hypot(poisson.errors[i], pearson.errors[i]))
            assert np.isfinite(err) and err > 0.0
            bucket.append(abs(poisson.params[i] - pearson.params[i]) / err)
        assert pearson.params[2] == pytest.approx(sigma_true, rel=0.05)
    print(f"W1 pearson-vs-poisson over 20 seeds: mean |dmu|={np.mean(dmu):.4f} "
          f"|dsigma|={np.mean(dsigma):.4f} sigma; max |dmu|={np.max(dmu):.4f} "
          f"|dsigma|={np.max(dsigma):.4f} sigma")
    # W1 criterion (decision memo item 1): the 20-seed average, not the max.
    assert np.mean(dmu) < 0.1
    assert np.mean(dsigma) < 0.1
    # sanity bound only: a single pathological seed must not hide a broken fit
    assert np.max(dmu) < 0.5 and np.max(dsigma) < 0.5


