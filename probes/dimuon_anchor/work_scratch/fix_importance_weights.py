"""Fix the importance weights: the likelihood must be evaluated at the SAMPLED truth.

The first version computed

    lp_new = log_prob(abc, z_ref)      proposal
    lp_obs = log_prob(abc, z_ref)      "likelihood" -- identical, so the ratio was 1

which made ESS exactly M and the weights meaningless. The likelihood for a candidate
truth z_m is the density of the residual that maps z_m to the OBSERVED event x:

    a_m = (pt_obs - pt_m) / pt_m ,  b_m = eta_obs - eta_m ,  c_m = wrap(phi_obs - phi_m)
    w   = log_prob(a_m | z_m) - log_prob(a_m | z_ref)

That is a genuine importance ratio: numerator at the sampled truth, denominator at the
proposal's reference point.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/per_event_posterior.py")
s = p.read_text(encoding="utf-8")

old = '''        samples = []
        logw = []
        for m in range(M_SAMPLES):
            g = torch.Generator().manual_seed(1000 + m)
            with torch.no_grad():
                abc, _ = net.sample(lpt, eta_ref, q, generator=g)
                lp_new = net.log_prob(abc, lpt, eta_ref, q)   # p(a | z_ref): the proposal
                lp_obs = net.log_prob(abc, lpt, eta_ref, q)   # likelihood at the observed point
            a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
            pt_t = np.asarray(pt_ref) / (1 + a)
            eta_t = eta_ref.numpy() - b
            phi_t = phi_obs - c
            samples.append(np.stack([pt_t, eta_t, phi_t], -1))
            logw.append((lp_obs - lp_new).numpy())'''

new = '''        pt_obs_t = torch.as_tensor(pt_obs, dtype=torch.float32)
        eta_obs_t = torch.as_tensor(eta_obs, dtype=torch.float32)
        phi_obs_t = torch.as_tensor(phi_obs, dtype=torch.float32)
        samples = []
        logw = []
        for m in range(M_SAMPLES):
            g = torch.Generator().manual_seed(1000 + m)
            with torch.no_grad():
                abc, _ = net.sample(lpt, eta_ref, q, generator=g)
                a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
                pt_t = np.asarray(pt_ref) / (1 + a)
                eta_t = eta_ref.numpy() - b
                phi_t = phi_obs - c
                # the residual that maps the SAMPLED truth to the OBSERVED event
                a_obs = (pt_obs - pt_t) / np.maximum(pt_t, 1e-9)
                b_obs = eta_obs - eta_t
                dphi = phi_obs - phi_t
                c_obs = (dphi + np.pi) % (2 * np.pi) - np.pi
                abc_obs = torch.as_tensor(np.stack([a_obs, b_obs, c_obs], -1),
                                          dtype=torch.float32)
                lp_obs = net.log_prob(
                    abc_obs,
                    torch.as_tensor(np.log(np.maximum(pt_t, 1e-9)) / 5, dtype=torch.float32),
                    torch.as_tensor(eta_t, dtype=torch.float32),
                    torch.zeros(pt_t.size, dtype=torch.float32))
                # proposal density: the same residual evaluated at the reference truth
                lp_prop = net.log_prob(abc, lpt, eta_ref, q)
            samples.append(np.stack([pt_t, eta_t, phi_t], -1))
            logw.append((lp_obs - lp_prop).numpy())'''

assert old in s, "sampling block not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("importance weights now use the true likelihood")
