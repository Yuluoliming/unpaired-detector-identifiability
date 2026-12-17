import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_rank.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
start = s.index("def cell_truth(")
end = s.index("def predict_width(")
new = '''def cell_truth(lo, hi, cell):
    """Truth kinematics in one (|eta|, pT) cell, rebuilt at the exact mass.

    Returns {'tpt','teta','tphi','upt','ueta','uphi'} as flat float64 arrays.
    """
    d = load_window(lo, hi, cap=600_000)
    abseta = 0.5 * (np.abs(d["eta1"]) + np.abs(d["eta2"]))
    apt = 0.5 * (d["pt1"] + d["pt2"])
    sel = ((abseta >= cell[0]) & (abseta < cell[1])
           & (apt >= cell[2]) & (apt < cell[3]))
    if sel.sum() < 500:
        return None
    idx_all = np.where(sel)[0]
    take = np.random.default_rng(0).choice(idx_all.size,
                                           size=min(N_PER_CELL, idx_all.size),
                                           replace=False)
    idx = idx_all[take]
    mu1, mu2 = rebuild_at_mass_4vec(
        d["pt1"][idx].astype(np.float64), d["eta1"][idx].astype(np.float64),
        d["phi1"][idx].astype(np.float64), d["pt2"][idx].astype(np.float64),
        d["eta2"][idx].astype(np.float64), d["phi2"][idx].astype(np.float64), M0)

    def flat(x):
        return np.asarray(x, dtype=np.float64).reshape(-1)

    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    return {"tpt": flat(k1["pt"]), "teta": flat(k1["eta"]), "tphi": flat(k1["phi"]),
            "upt": flat(k2["pt"]), "ueta": flat(k2["eta"]), "uphi": flat(k2["phi"])}


'''
s = s[:start] + new + s[end:]
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("cell_truth rewritten cleanly")
