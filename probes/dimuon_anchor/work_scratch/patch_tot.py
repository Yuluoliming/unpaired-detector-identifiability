import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
'''def core_scales(enc, pt, eta, q):
    """Decoder's core sigma for (a, b, c) at the given kinematics."""
    with torch.no_grad():
        lp = torch.log(torch.as_tensor(pt, dtype=torch.float32,
                                      device=enc.device).clamp_min(1e-3))
        et = torch.as_tensor(eta, dtype=torch.float32, device=enc.device)
        qq = torch.as_tensor(q, dtype=torch.float32, device=enc.device)
        s = enc.sim.model.core_sigma(lp, et, qq).cpu().numpy()
    return s[:, 0], s[:, 1], s[:, 2]      # sigma_a, sigma_eta, sigma_phi''',
'''def total_scales(enc, pt, eta, q):
    """TOTAL per-dimension dispersion of the decoder at the given kinematics.

    A first version used `core_sigma`, which is only the core component of the
    scale mixture. Measured against the model's own sampling, the total is
    1.3-1.9x wider (mixture tails plus the correlation factors), so a fit using
    the core width treats a pT correction as 1.7x more expensive than it really
    is and dumps the whole mass correction into the common scale.

    Var_d = sum_k w_k [ D_{k,d}^2 * (1 + sum_{j<d} C_{dj}^2) + mu_{k,d}^2 ]
            - (sum_k w_k mu_{k,d})^2
    """
    with torch.no_grad():
        lp = torch.log(torch.as_tensor(pt, dtype=torch.float32,
                                      device=enc.device).clamp_min(1e-3))
        et = torch.as_tensor(eta, dtype=torch.float32, device=enc.device)
        qq = torch.as_tensor(q, dtype=torch.float32, device=enc.device)
        w, mu, L = enc.sim.model.params(lp, et, qq)     # (N,K), (N,K,3), (N,K,3,3)
        wk = torch.exp(w).cpu().numpy()
        muk = mu.cpu().numpy()
        Lk = L.cpu().numpy()
    n, k, d = muk.shape
    var = np.zeros((n, d))
    for kk in range(k):
        for dd in range(d):
            # row dd of L_k: variances add the squares of that whole row
            var[:, dd] += wk[:, kk] * ((Lk[:, kk, dd, :] ** 2).sum(axis=1)
                                       + muk[:, kk, dd] ** 2)
    mean = (wk[:, :, None] * muk).sum(axis=1)
    var -= mean ** 2
    sd = np.sqrt(np.clip(var, 1e-18, None))
    return sd[:, 0], sd[:, 1], sd[:, 2]''')
s = s.replace("        sa1, _, sc1 = core_scales(enc, sl[\"pt1\"], sl[\"eta1\"], sl[\"q1\"])\n"
              "        sa2, _, sc2 = core_scales(enc, sl[\"pt2\"], sl[\"eta2\"], sl[\"q2\"])",
              "        sa1, sb1, sc1 = total_scales(enc, sl[\"pt1\"], sl[\"eta1\"], sl[\"q1\"])\n"
              "        sa2, sb2, sc2 = total_scales(enc, sl[\"pt2\"], sl[\"eta2\"], sl[\"q2\"])")
s = s.replace("        sb1, sb2 = core_scales(enc, sl[\"pt1\"], sl[\"eta1\"], sl[\"q1\"])[1], \\\n"
              "                   core_scales(enc, sl[\"pt2\"], sl[\"eta2\"], sl[\"q2\"])[1]\n", "")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: total dispersion prior")
