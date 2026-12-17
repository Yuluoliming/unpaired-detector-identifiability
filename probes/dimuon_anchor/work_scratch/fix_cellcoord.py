import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/extA_likeforlike.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''def pair_obs(pt1, eta1, phi1, pt2, eta2, phi2):
    """Pair |eta| and pT from the two muons."""
    px = pt1 * np.cos(phi1) + pt2 * np.cos(phi2)
    py = pt1 * np.sin(phi1) + pt2 * np.sin(phi2)
    pz = pt1 * np.sinh(eta1) + pt2 * np.sinh(eta2)
    pt = np.sqrt(px * px + py * py)
    p = np.sqrt(px * px + py * py + pz * pz)
    arg = np.clip(pz / np.maximum(p, 1e-9), -1, 1)
    y = 0.5 * np.log((1 + arg) / np.maximum(1 - arg, 1e-9))
    return np.abs(y), pt''',
'''def pair_obs(pt1, eta1, phi1, pt2, eta2, phi2):
    """The anchor's OWN cell coordinates (measure_anchor.py lines 203-204):

        abseta = 0.5 * (|eta1| + |eta2|)
        apt    = 0.5 * (pt1 + pt2)

    i.e. the mean muon |eta| and the mean muon pT. Not the pair pT -- using the
    pair pT selected cells that are empty, which is what the previous run did.
    """
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    return abseta, apt''')
s = s.replace('''CELLS = {
    "jpsi_central": ("jpsi", 0, 0, (0.0, 0.6), (3.5, 5.0)),
    "jpsi_highpt":  ("jpsi", 0, 3, (0.0, 0.6), (15.0, 40.0)),
    "z_pt40":       ("z", 0, 4, (0.0, 0.6), (40.0, 200.0)),
}''',
'''CELLS = {
    "jpsi_pT8_15":  ("jpsi", 0, 2, (0.0, 0.6), (8.0, 15.0)),
    "jpsi_pT15_40": ("jpsi", 0, 3, (0.0, 0.6), (15.0, 40.0)),
    "z_pT15_40":    ("z", 0, 1, (0.0, 0.6), (15.0, 40.0)),
    "z_pT40_200":   ("z", 0, 2, (0.0, 0.6), (40.0, 200.0)),
}''')
p.write_text(s, encoding="utf-8", newline="\n")
print("cell coordinates now match measure_anchor.py")
