import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_pair.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''def encode_pairs(enc, kin: dict, m0: float, chunk: int = 200_000) -> dict:''',
'''def solve_mass_scale(pt1, eta1, phi1, pt2, eta2, phi2, m0, iters: int = 12):
    """Solve m(s * p_i) = m0 for the common scale s.

    WHY NOT s = m0 / m_reco
    -----------------------
    Scaling only pT (with eta and phi fixed) scales the 3-momentum linearly, but
    the energy is E_i = sqrt(p_i^2 + m_mu^2) and the muon-mass term does NOT
    scale. So m(s) is only asymptotically linear in s. Measured on 200k synthetic
    pairs: the naive s = m0/m gives a median deviation of 2.3e-3 (consistent with
    (m_mu/E)^2) and up to 0.82 for pairs far from m0. The "exact projection" claim
    in the first version of this module was therefore wrong.

    m(s) is monotone in s, so a fixed-point iteration in log s converges to
    machine precision in a handful of steps.
    """
    s = m0 / np.clip(dimuon_mass(pt1, eta1, phi1, pt2, eta2, phi2), 1e-6, None)
    for _ in range(iters):
        m = dimuon_mass(pt1 * s, eta1, phi1, pt2 * s, eta2, phi2)
        s = s * (m0 / np.clip(m, 1e-9, None))
    return s


def encode_pairs(enc, kin: dict, m0: float, chunk: int | None = None,
                 bayes: bool = True) -> dict:''')
s = s.replace('''        a1[s:e] = o1["a_mean"]; a2[s:e] = o2["a_mean"]
        sd1[s:e] = o1["a_sd"];  sd2[s:e] = o2["a_sd"]''',
'''        a1[s:e] = o1["a_mean"]; a2[s:e] = o2["a_mean"]
        sd1[s:e] = o1["a_sd"];  sd2[s:e] = o2["a_sd"]
    if not bayes:
        # control run: no Bayes step, only the mass projection. Isolates whether
        # the posterior mean helps or hurts.
        a1[:] = 0.0
        a2[:] = 0.0
        sd1[:] = 0.0
        sd2[:] = 0.0''')
s = s.replace('''    m_bayes = dimuon_mass(pt1_b, eta1, phi1, pt2_b, eta2, phi2)
    scale = m0 / np.clip(m_bayes, 1e-6, None)''',
'''    m_bayes = dimuon_mass(pt1_b, eta1, phi1, pt2_b, eta2, phi2)
    scale = solve_mass_scale(pt1_b, eta1, phi1, pt2_b, eta2, phi2, m0)''')
s = s.replace('''    for s in range(0, n, chunk):''', '''    if chunk is None:
        chunk = 200_000
    for s in range(0, n, chunk):''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: iterative mass solve + bayes control flag")
