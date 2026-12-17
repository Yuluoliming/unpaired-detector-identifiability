import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder_kinfit.py")
s = p.read_text(encoding="utf-8")

# 4-parameter fit: add eta-opening x
s = s.replace(
'''def kinfit_pass(pt1, eta1, phi1, pt2, eta2, phi2, m0, su, sv, sw,
                iters: int = 3):
    pt1 = pt1.copy(); pt2 = pt2.copy(); phi1 = phi1.copy(); phi2 = phi2.copy()''',
'''def kinfit_pass(pt1, eta1, phi1, pt2, eta2, phi2, m0, su, sv, sw, sx=None,
                iters: int = 3):
    """Four-parameter constrained fit: u (common pT scale), v (pT asymmetry),
    w (azimuthal opening), x (polar opening).

    x was added after measuring that a three-parameter fit still left the
    unweighted per-muon pT rms worse than doing nothing: the mass also depends on
    the polar opening angle, which the first version never touched.
    """
    if sx is None:
        sx = sw
    pt1 = pt1.copy(); pt2 = pt2.copy(); phi1 = phi1.copy(); phi2 = phi2.copy()
    eta1 = eta1.copy(); eta2 = eta2.copy()
    chi2 = np.zeros_like(pt1)''')
s = s.replace(
'''        def m_at(u, v, w):
            return mass_of(pt1 * (1 + u + v), eta1, wrap(phi1 + w),
                           pt2 * (1 + u - v), eta2, wrap(phi2 - w))
        h = 1e-4
        g_u = (m_at(h, 0, 0) - m_at(-h, 0, 0)) / (2 * h)
        g_v = (m_at(0, h, 0) - m_at(0, -h, 0)) / (2 * h)
        g_w = (m_at(0, 0, h) - m_at(0, 0, -h)) / (2 * h)
        g = np.stack([g_u, g_v, g_w], axis=1)          # (N, 3)
        C = np.stack([su ** 2, sv ** 2, sw ** 2], axis=1)   # (N, 3)
        denom = np.maximum((g * g * C).sum(axis=1), 1e-12)
        k = r / denom
        du = C[:, 0] * g[:, 0] * k
        dv = C[:, 1] * g[:, 1] * k
        dw = C[:, 2] * g[:, 2] * k
        # keep the correction within 5 prior widths
        du = np.clip(du, -5 * su, 5 * su)
        dv = np.clip(dv, -5 * sv, 5 * sv)
        dw = np.clip(dw, -5 * sw, 5 * sw)
        pt1 = pt1 * (1 + du + dv)
        pt2 = pt2 * (1 + du - dv)
        phi1 = wrap(phi1 + dw)
        phi2 = wrap(phi2 - dw)
    return pt1, phi1, pt2, phi2''',
'''        def m_at(u, v, w, x):
            return mass_of(pt1 * (1 + u + v), eta1 + x, wrap(phi1 + w),
                           pt2 * (1 + u - v), eta2 - x, wrap(phi2 - w))
        h = 1e-4
        g_u = (m_at(h, 0, 0, 0) - m_at(-h, 0, 0, 0)) / (2 * h)
        g_v = (m_at(0, h, 0, 0) - m_at(0, -h, 0, 0)) / (2 * h)
        g_w = (m_at(0, 0, h, 0) - m_at(0, 0, -h, 0)) / (2 * h)
        g_x = (m_at(0, 0, 0, h) - m_at(0, 0, 0, -h)) / (2 * h)
        g = np.stack([g_u, g_v, g_w, g_x], axis=1)          # (N, 4)
        C = np.stack([su ** 2, sv ** 2, sw ** 2, sx ** 2], axis=1)
        denom = np.maximum((g * g * C).sum(axis=1), 1e-12)
        k = r / denom
        du = np.clip(C[:, 0] * g[:, 0] * k, -5 * su, 5 * su)
        dv = np.clip(C[:, 1] * g[:, 1] * k, -5 * sv, 5 * sv)
        dw = np.clip(C[:, 2] * g[:, 2] * k, -5 * sw, 5 * sw)
        dx = np.clip(C[:, 3] * g[:, 3] * k, -5 * sx, 5 * sx)
        chi2 += (du / su) ** 2 + (dv / sv) ** 2 + (dw / sw) ** 2 + (dx / sx) ** 2
        pt1 = pt1 * (1 + du + dv)
        pt2 = pt2 * (1 + du - dv)
        phi1 = wrap(phi1 + dw)
        phi2 = wrap(phi2 - dw)
        eta1 = eta1 + dx
        eta2 = eta2 - dx
    return pt1, eta1, phi1, pt2, eta2, phi2, chi2''')
s = s.replace(
'''        su = 0.5 * np.hypot(sa1, sa2)
        sv = 0.5 * np.hypot(sa1, sa2)
        sw = 0.5 * np.hypot(sc1, sc2)
        p1, f1, p2, f2 = kinfit_pass(sl["pt1"], sl["eta1"], sl["phi1"],
                                     sl["pt2"], sl["eta2"], sl["phi2"],
                                     m0, su, sv, sw)
        out["pt1"][s:e] = p1; out["phi1"][s:e] = f1
        out["pt2"][s:e] = p2; out["phi2"][s:e] = f2''',
'''        sb1, sb2 = core_scales(enc, sl["pt1"], sl["eta1"], sl["q1"])[1], \\
                   core_scales(enc, sl["pt2"], sl["eta2"], sl["q2"])[1]
        su = 0.5 * np.hypot(sa1, sa2)
        sv = 0.5 * np.hypot(sa1, sa2)
        sw = 0.5 * np.hypot(sc1, sc2)
        sx = 0.5 * np.hypot(sb1, sb2)
        p1, e1, f1, p2, e2, f2, c2v = kinfit_pass(
            sl["pt1"], sl["eta1"], sl["phi1"], sl["pt2"], sl["eta2"],
            sl["phi2"], m0, su, sv, sw, sx)
        out["pt1"][s:e] = p1; out["phi1"][s:e] = f1; out["eta1"][s:e] = e1
        out["pt2"][s:e] = p2; out["phi2"][s:e] = f2; out["eta2"][s:e] = e2
        out.setdefault("chi2", np.zeros(n))[s:e] = c2v if False else 0.0''')
s = s.replace('out = {k: np.empty(n) for k in ("pt1", "phi1", "pt2", "phi2")}',
              'out = {k: np.empty(n) for k in ("pt1", "phi1", "pt2", "phi2", "eta1", "eta2")}')
s = s.replace('    out["eta1"] = np.asarray(kin["eta1"], np.float64)\n    out["eta2"] = np.asarray(kin["eta2"], np.float64)\n', '')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: 4-parameter fit incl. eta opening")
