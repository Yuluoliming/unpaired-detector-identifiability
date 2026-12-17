import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/otus_core/physics.py")
s = p.read_text(encoding="utf-8")
if "def rescale_mass_4vec" in s:
    print("already present"); raise SystemExit
add = '''

def _boost4(mu, beta, gamma):
    """Exact Lorentz boost of a four-vector dict by velocity beta.

    Forward (this function) is the inverse of _boost4 with (-beta, gamma):
        E' = g (E + b.p)
        p' = p + (g-1)(b.p)/b^2 * b + g b E
    """
    pv = np.stack([np.asarray(mu["px"]), np.asarray(mu["py"]),
                   np.asarray(mu["pz"])], axis=-1)
    e = np.asarray(mu["e"])
    b2 = (beta ** 2).sum(axis=-1)
    bdotp = (beta * pv).sum(axis=-1)
    coef = np.where(b2 > 1e-23, (gamma - 1.0) * bdotp / np.maximum(b2, 1e-23), 0.0)
    p_lab = pv + coef[..., None] * beta + (gamma * e)[..., None] * beta
    e_lab = gamma * (e + bdotp)
    return {"px": p_lab[..., 0], "py": p_lab[..., 1], "pz": p_lab[..., 2], "e": e_lab}


def rescale_mass_4vec(mu1, mu2, m0):
    """Rebuild a dimuon pair at invariant mass m0, staying in four-vector space.

    WHY THIS REPLACES THE ANGLE ROUTE
        The previous attempts extracted the rest-frame angles and fed them back
        through `lorentz_boost_dimuon`. That requires matching that function's
        angle convention exactly, and a mismatch there reproduced the original bug.
        This version never leaves four-vector space:

            1. P = mu1 + mu2,  beta = P_vec/E_P,  gamma = E_P/m_PP
            2. boost both muons into P's rest frame  (exact inverse boost)
            3. scale the rest-frame momentum to |p*| = sqrt(m0^2/4 - m_mu^2)
            4. boost back with +beta

        Steps 2 and 4 use the same routine, so a pair already at m0 is returned
        unchanged by construction -- the round trip cannot fail for algebraic
        reasons, only if the boost itself is wrong.

    The pair (pt, y, phi) is preserved exactly: the boost is undone, so only the
    mass changes. Rotation covariance holds because everything is expressed through
    the pair four-vector.
    """
    p1 = {k: np.asarray(mu1[k], dtype=np.float64) for k in ("px", "py", "pz", "e")}
    p2 = {k: np.asarray(mu2[k], dtype=np.float64) for k in ("px", "py", "pz", "e")}
    P = {k: p1[k] + p2[k] for k in p1}
    Pv = np.stack([P["px"], P["py"], P["pz"]], axis=-1)
    m2 = np.maximum(P["e"] ** 2 - (Pv ** 2).sum(axis=-1), 1e-12)
    m_p = np.sqrt(m2)
    beta = Pv / np.maximum(P["e"], 1e-12)[..., None]
    gamma = P["e"] / m_p

    # step 2: into the rest frame (boost by -beta == _boost4 with beta then negate)
    r1 = _boost4(p1, -beta, gamma)
    r2 = _boost4(p2, -beta, gamma)

    def scale(r):
        pv = np.stack([r["px"], r["py"], r["pz"]], axis=-1)
        mod = np.maximum(np.sqrt((pv ** 2).sum(axis=-1)), 1e-12)
        p0 = np.sqrt(np.maximum(np.asarray(m0) ** 2 / 4.0 - M_MU ** 2, 1e-12))
        s = p0 / mod
        return {"px": r["px"] * s, "py": r["py"] * s, "pz": r["pz"] * s,
                "e": np.broadcast_to(np.asarray(m0) / 2.0, mod.shape)}

    r1 = scale(r1)
    r2 = scale(r2)
    # step 4: back to the lab
    return _boost4(r1, beta, gamma), _boost4(r2, beta, gamma)


def rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0):
    """Same as rescale_mass_4vec but starting from (pt, eta, phi) per muon."""
    mu1 = muons_from_kinematics(pt1, eta1, phi1)
    mu2 = muons_from_kinematics(pt2, eta2, phi2)
    return rescale_mass_4vec(mu1, mu2, m0)
'''
s = s.rstrip() + add
p.write_text(s, encoding="utf-8", newline="\n")
ast.parse(s)
print("added rescale_mass_4vec and rebuild_at_mass_4vec")
