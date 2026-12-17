import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/otus_core/physics.py")
s = p.read_text(encoding="utf-8")
if "def rebuild_at_mass" in s:
    print("already present"); raise SystemExit
add = '''

def rest_frame_directions(mu1, mu2):
    """Correct rest-frame direction of muon 1 in the dimuon rest frame.

    The pair four-momentum is P = mu1 + mu2. Boost both muons into P's rest frame
    with the exact Lorentz boost, and read off (eta*, phi*) from muon 1's
    momentum there. muon 2 is back-to-back.

    WHY THIS EXISTS
        The truth construction used to feed
            eta* = 0.5*(eta1 - eta2),  phi* = phi1 - phi_pair
        straight into `lorentz_boost_dimuon`. That is the pseudorapidity difference
        in the LAB, not the decay angle in the pair rest frame. It is only correct
        when the pair has no transverse boost. In this data set the median J/psi
        pair pT is 26 GeV, so it is wrong for essentially every event: a pair built
        at pT = 25 GeV with two 12.595 GeV muons comes back as 24.97 and 0.19 GeV,
        and rotating the event about the beam axis changes the answer.
        `qa_core.py` did not catch it because it only checked the FORWARD map
        (mass, pT, rapidity reproduced), never the inverse.
    """
    p1 = {k: np.asarray(mu1[k], dtype=np.float64) for k in ("px", "py", "pz", "e")}
    p2 = {k: np.asarray(mu2[k], dtype=np.float64) for k in ("px", "py", "pz", "e")}
    P = {k: p1[k] + p2[k] for k in p1}
    Pv = np.stack([P["px"], P["py"], P["pz"]], axis=-1)
    m2 = np.maximum(P["e"] ** 2 - (Pv ** 2).sum(axis=-1), 1e-12)
    m = np.sqrt(m2)
    beta = Pv / P["e"][..., None]
    b2 = (beta ** 2).sum(axis=-1)
    gamma = P["e"] / m
    out = {}
    for tag, p in (("1", p1), ("2", p2)):
        pv = np.stack([p["px"], p["py"], p["pz"]], axis=-1)
        bdotp = (beta * pv).sum(axis=-1)
        coef = np.where(b2 > 1e-23, (gamma - 1.0) * bdotp / np.maximum(b2, 1e-23), 0.0)
        ps = pv - coef[..., None] * beta - (gamma * p["e"])[..., None] * beta
        out[tag] = ps
    ps1 = out["1"]
    mod = np.maximum(np.sqrt((ps1 ** 2).sum(axis=-1)), 1e-12)
    uz = np.clip(ps1[..., 2] / mod, -1.0, 1.0)
    theta = np.arccos(uz)
    eta_cm = -np.log(np.tan(np.maximum(theta, 1e-9) / 2.0))
    phi_cm = np.arctan2(ps1[..., 1], ps1[..., 0])
    return eta_cm, phi_cm


def rebuild_at_mass(pt1, eta1, phi1, pt2, eta2, phi2, m0):
    """Rebuild an observed pair at the exact invariant mass m0.

    Preserves the pair's (pt, y, phi) and the DECAY ANGLES in the pair rest frame,
    which is the meaningful "keep the kinematics, change the mass" operation.
    It is the exact inverse of `lorentz_boost_dimuon` composed with a mass
    rescaling, so it must satisfy a round trip and rotation covariance.
    """
    mu1 = muons_from_kinematics(pt1, eta1, phi1)
    mu2 = muons_from_kinematics(pt2, eta2, phi2)
    eta_cm, phi_cm = rest_frame_directions(mu1, mu2)
    obs = pair_observables_from_muons(mu1, mu2)
    return lorentz_boost_dimuon(obs["pt"], obs["y"], obs["phi"],
                                np.broadcast_to(_arr(m0), np.shape(obs["pt"])),
                                eta_cm, phi_cm)


def pair_observables_from_muons(mu1, mu2):
    """Pair (m, pt, y, phi) from two muon four-vector dicts."""
    px = np.asarray(mu1["px"]) + np.asarray(mu2["px"])
    py = np.asarray(mu1["py"]) + np.asarray(mu2["py"])
    pz = np.asarray(mu1["pz"]) + np.asarray(mu2["pz"])
    e = np.asarray(mu1["e"]) + np.asarray(mu2["e"])
    pt = np.hypot(px, py)
    r = np.clip(pz / np.maximum(e, 1e-12), -0.999999999, 0.999999999)
    m2 = np.clip(e * e - px * px - py * py - pz * pz, 0.0, None)
    return {"m": np.sqrt(m2), "pt": pt,
            "y": 0.5 * np.log((1 + r) / (1 - r)),
            "phi": np.arctan2(py, px)}
'''
s = s.rstrip() + add
p.write_text(s, encoding="utf-8", newline="\n")
import ast; ast.parse(s)
print("added rest_frame_directions, rebuild_at_mass, pair_observables_from_muons")
