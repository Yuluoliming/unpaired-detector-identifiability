import sys, numpy as np
sys.stdout.reconfigure(encoding="utf-8")
out = {}
for tag in ["K_zero_0", "K_a_g0_1_3", "K_kappa_g1_2_7", "S_d_g0_3_11"]:
    p = np.load("part_%s.npz" % tag)
    out["S_obs_" + tag] = p["S_obs"]; out["S_model_at_zero_" + tag] = p["S_model_at_zero"]
    out["theta_hat_" + tag] = p["theta_hat"]; out["n_fits_" + tag] = p["n_fits"]
    out["chi2_" + tag] = p["chi2"]; out["pull_" + tag] = p["pull"]
for run in ["K_a_g0_1", "S_d_g0_3"]:
    p = np.load("m_%s.npz" % run)
    out["m_" + run] = p["m"]; out["m_n_fits_" + run] = p["m_n_fits"]
np.savez("answers.npz", **out)
print(len(out)); print({k: v.shape for k, v in out.items()})
