import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")

rw = '''

class PriorReweightedTruth(PriorTruth):
    """Prior truth, importance-reweighted to the DATA's acceptance.

    The generator prior is physical but covers the wrong kinematics: measured
    median pair pT is 2.05 GeV for the Pythia J/psi prior against 26.08 GeV in
    this trigger stream, a factor 12.7. Training on the raw prior leaves every
    high-pT anchor bin without truth events, so those bins are never calibrated
    and the closure collapses to 1/36.

    Reweighting in pair pT keeps the generator's PHYSICS (the shape it was built
    to provide) and takes only the ACCEPTANCE from the data. This must be stated
    wherever the result is quoted: the truth is then no longer purely generator
    level. Z needs no reweighting (ratio 0.97); the quarkonia need 4-13x.
    """

    def __init__(self, region: str, n: int, seed: int, device):
        zp = ROOT / "work" / "zpriors" / "dimuon_zprior.npz"
        with np.load(zp) as z:
            arr = {k.split("__")[1]: z[k].astype(np.float64)
                   for k in z.files if k.startswith(f"{region}__")}
        edges = np.load(HISTS)[f"m_edges_{region}"]
        kin = load_kinematics(float(edges[0]), float(edges[-1]))
        grid = np.linspace(0.0, 30.0, 31)
        hp, _ = np.histogram(arr["pt"], bins=grid)
        hd, _ = np.histogram(kin["pt"], bins=grid)
        # ratio with a floor so empty prior bins do not become infinite weights
        ratio = (hd + 1.0) / (hp + 1.0)
        idx = np.clip(np.searchsorted(grid, arr["pt"], side="right") - 1,
                      0, grid.size - 2)
        w = ratio[idx]
        w = w / w.sum()
        rng = np.random.default_rng(seed)
        take = rng.choice(arr["pt1"].size, size=n, p=w)
        self.mass = float(np.median(arr["m"][take]))
        self.n = n
        for tag in ("1", "2"):
            for col in ("pt", "eta", "phi"):
                setattr(self, f"{col}{tag}",
                        torch.as_tensor(arr[f"{col}{tag}"][take],
                                        dtype=torch.float32, device=device))
        self.q = {"1": torch.as_tensor(arr["q1"][take], dtype=torch.float32, device=device),
                  "2": torch.as_tensor(arr["q2"][take], dtype=torch.float32, device=device)}
        self.truth_mass_dev = float(np.max(np.abs(arr["m"][take]
                                                  - RESONANCES[region].mass)))
'''
s = s.replace("\n\ndef sample_bins_v2(", rw + "\n\ndef sample_bins_v2(")
s = s.replace('''    ap.add_argument("--truth-source", choices=["data", "prior"], default="data",''',
              '''    ap.add_argument("--truth-source",
                    choices=["data", "prior", "prior_rw"], default="data",''')
s = s.replace('        make = TruthMixture if args.truth_source == "data" else PriorTruth',
'''        _MAKE = {"data": TruthMixture, "prior": PriorTruth,
                 "prior_rw": PriorReweightedTruth}
        make = _MAKE[args.truth_source]''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched PriorReweightedTruth")
