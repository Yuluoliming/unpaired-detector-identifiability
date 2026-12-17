import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/shape_objective.py")
s = p.read_text(encoding="utf-8")
add = '''

# --------------------------------------------------------------------------- #
# peak-position-only targets
# --------------------------------------------------------------------------- #
# A wide resonance cannot supply a RESOLUTION target: the mass shape is
# degenerate with the background and with QED final-state radiation. Its fitted
# PEAK POSITION, however, is a clean constraint on the momentum scale, and that
# is exactly what a resonance is good for.
#
# This was found the hard way: the Z produced zero training bins because its
# usable slices fail the "clean Gaussian core" ladder (fracs[1] = 0.23-0.33
# against a required > 0.45), the loss silently skipped the region, and the
# pipeline kept claiming a J/psi + Z training set. The Z now contributes the one
# thing it can constrain.
POSITION_ONLY_REGIONS = ("z",)


def load_position_targets() -> dict:
    """{(region, ieta, ipt): {'mu', 'sigma', 'n'}} for position-only regions."""
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    targets: dict = {}
    for region in POSITION_ONLY_REGIONS:
        spec = summ["regions"].get(region)
        if not spec:
            continue
        for s in spec.get("slices", []):
            if not s.get("usable") or s["n_window"] < MIN_WINDOW:
                continue
            f = s.get("fit") or {}
            mu, sigma = float(f.get("mu", np.nan)), float(f.get("sigma", np.nan))
            if not (np.isfinite(mu) and np.isfinite(sigma) and sigma > 0):
                continue
            ieta = _bin_of(0.5 * (s["abseta"][0] + s["abseta"][1]), ETA_EDGES, N_ETA)
            ipt = _bin_of(0.5 * (s["apt"][0] + s["apt"][1]), PT_EDGES, N_PT)
            targets[(region, ieta, ipt)] = {"mu": mu, "sigma": sigma,
                                            "n": int(s["n_window"])}
    return targets
'''
p.write_text(s + add, encoding="utf-8", newline="\n")
print("added load_position_targets()")
