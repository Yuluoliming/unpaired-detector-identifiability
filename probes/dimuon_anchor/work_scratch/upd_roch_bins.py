import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rochester_baseline.py")
s = p.read_text(encoding="utf-8")
old = '''        rep["regions"][region] = {"n_bins": n, "n_pass": npass,
                                  "median_ratio": float(np.median(ratios)) if ratios else None,
                                  "in_sample": region == "jpsi"}'''
new = '''        rep["regions"][region] = {"n_bins": n, "n_pass": npass,
                                  "median_ratio": float(np.median(ratios)) if ratios else None,
                                  "in_sample": region == "jpsi",
                                  "per_bin": [{"ieta": int(k[0]), "ipt": int(k[1]),
                                               "ratio": float(ss / sm),
                                               "sigma_meas": float(sm)}
                                              for k, ss, ms, sm, mm in rows]}'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("rochester_baseline.py now stores per-bin rows for a matched comparison")
