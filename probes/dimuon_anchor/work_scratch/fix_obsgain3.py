import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/observable_gain.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

# replace the observables() function with two definitions:
#   mass        : core width of the reconstructed mass
#   theta_resid : width of (opening angle) - (opening angle of the unsmeared truth),
#                 which removes the kinematic spread across events in a cell
old_start = s.index("def observables(g):")
old_end = s.index("def jacobian(truths, theta):")
new = '''def opening_angle(g):
    """Laboratory opening angle between the two muons."""
    m1, m2 = g
    px1 = m1["pt"] * np.cos(m1["phi"]); py1 = m1["pt"] * np.sin(m1["phi"])
    pz1 = m1["pt"] * np.sinh(m1["eta"])
    px2 = m2["pt"] * np.cos(m2["phi"]); py2 = m2["pt"] * np.sin(m2["phi"])
    pz2 = m2["pt"] * np.sinh(m2["eta"])
    p1 = np.stack([px1, py1, pz1], -1); p2 = np.stack([px2, py2, pz2], -1)
    cos = (p1 * p2).sum(-1) / (np.linalg.norm(p1, axis=-1) * np.linalg.norm(p2, axis=-1))
    return np.arccos(np.clip(cos, -1, 1))


def mass_of(g):
    m1, m2 = g
    px1 = m1["pt"] * np.cos(m1["phi"]); py1 = m1["pt"] * np.sin(m1["phi"])
    pz1 = m1["pt"] * np.sinh(m1["eta"])
    px2 = m2["pt"] * np.cos(m2["phi"]); py2 = m2["pt"] * np.sin(m2["phi"])
    pz2 = m2["pt"] * np.sinh(m2["eta"])
    e1 = np.sqrt(px1**2 + py1**2 + pz1**2 + MU**2)
    e2 = np.sqrt(px2**2 + py2**2 + pz2**2 + MU**2)
    m2s = (e1 + e2)**2 - (px1 + px2)**2 - (py1 + py2)**2 - (pz1 + pz2)**2
    return np.sqrt(np.clip(m2s, 1e-8, None))


def observables(g, truth=None):
    """Mass width, and the opening-angle RESIDUAL width.

    The raw opening-angle width across a cell is dominated by the spread of the
    pairs' own kinematics, not by the smearing. The residual against the unsmeared
    truth of the SAME event removes that spread, which is the observable that
    should be sensitive to the angular resolution.
    """
    s_m, _ = soft_core_sigma(torch.as_tensor(mass_of(g), dtype=torch.float32), M0)
    ang = opening_angle(g)
    if truth is None:
        w_ang = 0.5 * (np.percentile(ang, 84) - np.percentile(ang, 16))
    else:
        d = ang - opening_angle(truth)
        w_ang = 0.5 * (np.percentile(d, 84) - np.percentile(d, 16))
    return float(s_m), float(w_ang)


'''
s = s[:old_start] + new + s[old_end:]

# jacobian: feed the unsmeared truth so the residual is computed event by event
s = s.replace('''    base = [observables(apply_response(truths[c], theta)) for c in cells]''',
              '''    unsmeared = [{k: truths[c][k].copy() for k in truths[c]}
                 for c in cells]
    base = [observables(apply_response(truths[c], theta), unsmeared[j])
            for j, c in enumerate(cells)]''')
s = s.replace('''            sp, ap = observables(apply_response(truths[c], tp))
            sm, am = observables(apply_response(truths[c], tm))''',
              '''            sp, ap = observables(apply_response(truths[c], tp), unsmeared[j])
            sm, am = observables(apply_response(truths[c], tm), unsmeared[j])''')
s = s.replace('for j, c in enumerate(cells):\n            sp, ap',
              'for j, c in enumerate(cells):\n            sp, ap')
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("observable redefined as the opening-angle RESIDUAL against the unsmeared truth")
