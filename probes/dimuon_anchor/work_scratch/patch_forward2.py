import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/validate_forward.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
"""from ml.validate_simulator import load_real  # noqa: E402""",
"""# NOTE: validate_simulator.load_real truncates each region to a NARROW mass
# window (Upsilon: 9.25-9.68) which is narrower than the anchor fit range
# (9.10-9.86). Fitting a truncated peak returned 160.9 MeV where the anchor says
# 60.25 MeV. Loading over the anchor's full range is mandatory for estimator
# equivalence.""")

s = s.replace(
"""def main() -> int:
    ap = argparse.ArgumentParser()""",
"""DSET = ROOT / "work" / "datasets" / "dimuon_pairs_v1"
MAX_PAIRS = {"jpsi": 400_000, "psi2s": 300_000, "ups1s": 300_000, "z": 400_000}


def load_real_wide(region: str, m_lo: float, m_hi: float) -> dict:
    \"\"\"Load real pairs over the anchor's full mass range (no inner truncation).\"\"\"
    cap = MAX_PAIRS[region]
    keys = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")
    acc = {k: [] for k in keys}
    acc["m"] = []
    tot = 0
    for sh in sorted(DSET.glob("part-*.npz")):
        with np.load(sh) as z:
            m = z["m"]
            sel = (m >= m_lo) & (m <= m_hi)
            if not sel.any():
                continue
            for k in keys:
                acc[k].append(z[k][sel].astype(np.float64))
            acc["m"].append(m[sel])
            tot += int(sel.sum())
        if tot >= cap:
            break
    return {k: np.concatenate(v)[:cap] for k, v in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser()""")

s = s.replace(
"""        d = load_real(region)
        m0 = RESONANCES[region].mass
        k1, k2 = build_truth_from_observed(d, m0)""",
"""        _edges = _hz[f"m_edges_{region}"]
        d = load_real_wide(region, float(_edges[0]), float(_edges[-1]))
        m0 = RESONANCES[region].mass
        k1, k2 = build_truth_from_observed(d, m0)""")
p.write_text(s, encoding="utf-8")
print("patched")
