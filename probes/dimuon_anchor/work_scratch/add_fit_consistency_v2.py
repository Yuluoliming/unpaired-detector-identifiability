"""Make check_fit_consistency write the artifact the paper now cites.

The paper quotes "38 of 41 within 5%, median ratio 1.000" and points at
`fit_consistency.json`, which did not exist: the script only printed to stdout.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/check_fit_consistency.py")
s = p.read_text(encoding="utf-8")

if "TOL = 0.05" not in s:
    anchor = 'HISTS = ROOT / "work" / "hists" / "anchor_mass_hists.npz"'
    s = s.replace(anchor,
                  "# agreement tolerance between two fitters on the SAME histogram.\n"
                  "# This is not the closure acceptance band.\nTOL = 0.05\n\n" + anchor, 1)

s = s.replace("    ratios = []\n", "    ratios = []\n    per_slice = []\n", 1)

old = '''            print(f"{region:7s} {s['abseta'][0]:.1f}-{s['abseta'][1]:.1f}  "
                  f"{s['apt'][0]:5.1f}-{s['apt'][1]:6.1f} {a*1000:9.2f} "
                  f"{r['sigma']*1000:9.2f} {ratio:7.3f}")'''
new = '''            print(f"{region:7s} {s['abseta'][0]:.1f}-{s['abseta'][1]:.1f}  "
                  f"{s['apt'][0]:5.1f}-{s['apt'][1]:6.1f} {a*1000:9.2f} "
                  f"{r['sigma']*1000:9.2f} {ratio:7.3f}")
            per_slice.append({"region": region, "abseta": s["abseta"], "apt": s["apt"],
                              "anchor_MeV": a * 1000, "repro_MeV": r["sigma"] * 1000,
                              "ratio": ratio})'''
assert old in s, "print block not found"
s = s.replace(old, new, 1)

old_tail = '''        ok = np.abs(r - 1) <= 0.05
        print(f"within 5%: {ok.sum()}/{len(r)}")
    return 0'''
new_tail = '''        ok = np.abs(r - 1) <= TOL
        print(f"within {TOL*100:.0f}%: {ok.sum()}/{len(r)}")
        out = ROOT / "results" / "ml" / "fit_consistency.json"
        out.write_text(json.dumps({
            "n_slices": int(len(r)),
            "tolerance": TOL,
            "median_ratio": float(np.median(r)),
            "max_abs_dev": float(np.max(np.abs(r - 1))),
            "n_within_tolerance": int(ok.sum()),
            "per_slice": per_slice,
            "note": ("a re-fit of the stored anchor histograms with the validation "
                     "fitter, not a re-measurement of the data"),
        }, indent=1), encoding="utf-8")
        print(f"wrote {out}")
    return 0'''
assert old_tail in s, "tail not found"
s = s.replace(old_tail, new_tail, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("check_fit_consistency now writes results/ml/fit_consistency.json")
