import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")

# 1) prior-backed truth sample
cls = '''

class PriorTruth:
    """Truth sample taken DIRECTLY from the physics prior (z-space).

    This is the z-space training mode: the truth kinematics come from the
    generator (Madgraph+Pythia for Z, Pythia `Onia:all(3S1)` for the quarkonia),
    not from the observed data. The two modes answer different questions:

      data mode   : does the response close when the truth follows the DATA's
                    kinematics? (acceptance already folded in, so the response
                    is the only unknown)
      prior mode  : does the response close when the truth follows the
                    generator? Any residual mismatch is then the trigger
                    acceptance, which the response cannot absorb.

    `truth_mass_dev` is not zero here by construction: the Z prior legitimately
    peaks 0.435% below the PDG mass because of QED final-state radiation.
    """

    def __init__(self, region: str, n: int, seed: int, device):
        zp = ROOT / "work" / "zpriors" / "dimuon_zprior.npz"
        with np.load(zp) as z:
            keys = [k for k in z.files if k.startswith(f"{region}__")]
            if not keys:
                raise KeyError(f"no prior for {region} in {zp}")
            arr = {k.split("__")[1]: z[k].astype(np.float64) for k in keys}
        rng = np.random.default_rng(seed)
        take = rng.integers(0, arr["pt1"].size, size=n)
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
s = s.replace("\n\ndef sample_bins_v2(", cls + "\n\ndef sample_bins_v2(")

# 2) CLI flag
s = s.replace('    ap.add_argument("--allow-heldout", action="store_true",',
'''    ap.add_argument("--truth-source", choices=["data", "prior"], default="data",
                    help="where the TRUTH kinematics come from: observed data "
                         "(acceptance folded in) or the MG5+Pythia prior")
    ap.add_argument("--allow-heldout", action="store_true",''')

# 3) use it
s = s.replace('        truths[r] = TruthMixture(r, args.n_pairs, seed=1000, device=device)',
'''        make = TruthMixture if args.truth_source == "data" else PriorTruth
        truths[r] = make(r, args.n_pairs, seed=1000, device=device)''')
s = s.replace('        print(f"  {r}: {args.n_pairs:,} truth pairs from observed kinematics, "',
              '        print(f"  {r}: {args.n_pairs:,} truth pairs from {args.truth_source}, "')
s = s.replace('        "truth_from_data": True, "n_pairs": args.n_pairs,',
              '        "truth_from_data": args.truth_source == "data",\n'
              '        "truth_source": args.truth_source, "n_pairs": args.n_pairs,')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched PriorTruth + --truth-source")
