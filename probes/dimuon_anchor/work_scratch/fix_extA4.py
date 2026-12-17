import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/extA_sideband.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''    zp = load_prior(region)
    sim = FastSimulator(str(CKPT), device="cpu", seed=11)
    take = np.random.default_rng(0).choice(zp["pt1"].size,
                                           size=min(n_events, zp["pt1"].size),
                                           replace=False)''',
'''    zp = load_prior(region)
    sim = FastSimulator(str(CKPT), device="cpu", seed=11)
    # ACCEPTANCE REWEIGHTING (the same idea as PriorReweightedTruth): the prior's
    # muons are far softer than the data's, and the response depends on pT, so an
    # unweighted template is systematically too wide. Without this the likelihood
    # simply asks for a narrower kernel and reports k at the scan boundary.
    grid = np.linspace(0.0, 60.0, 61)
    hp, _ = np.histogram(zp["pt"], bins=grid)
    hd_pt, _ = np.histogram(d["pt"], bins=grid)
    ratio = (hd_pt + 1.0) / (hp + 1.0)
    idx = np.clip(np.searchsorted(grid, zp["pt"], side="right") - 1, 0, grid.size - 2)
    w = ratio[idx]
    w = w / w.sum()
    take = np.random.default_rng(0).choice(zp["pt1"].size,
                                           size=min(n_events, zp["pt1"].size),
                                           replace=False, p=w)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("acceptance reweighting added to the template")
