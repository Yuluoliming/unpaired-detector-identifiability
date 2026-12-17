"""Make the fit-consistency check write an artifact.

The paper quotes "38 of 41 within 5%, median ratio 1.000" from this script, but the
script only prints to stdout, so the number had no artifact behind it and the paper
described it as "a ratio of exactly 1.000" rather than a 5% agreement. This adds the
write and records the tolerance actually used.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/check_fit_consistency.py")
s = p.read_text(encoding="utf-8")

old = '''    if ratios:
        r = np.array(ratios)
        print(f"\\nn={len(r)}  median ratio={np.median(r):.3f}  "
              f"max|ratio-1|={np.max(np.abs(r-1)):.3f}")
        ok = np.abs(r - 1) <= 0.05
        print(f"within 5%: {ok.sum()}/{len(r)}")
    return 0'''
new = '''    if ratios:
        r = np.array(ratios)
        ok = np.abs(r - 1) <= TOL
        print(f"\\nn={len(r)}  median ratio={np.median(r):.3f}  "
              f"max|ratio-1|={np.max(np.abs(r-1)):.3f}")
        print(f"within {TOL*100:.0f}%: {ok.sum()}/{len(r)}")
        import json
        out = ROOT / "results" / "ml" / "fit_consistency.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "n_slices": int(len(r)),
            "tolerance": TOL,
            "median_ratio": float(np.median(r)),
            "max_abs_dev": float(np.max(np.abs(r - 1))),
            "n_within_tolerance": int(ok.sum()),
            "per_slice": rows,
            "note": ("this is a re-fit of the stored anchor histograms, not a "
                     "re-measurement of the data"),
        }, indent=1), encoding="utf-8")
        print(f"wrote {out}")
    return 0'''
assert old in s, "tail of check_fit_consistency not found"
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("check_fit_consistency now writes results/ml/fit_consistency.json")
