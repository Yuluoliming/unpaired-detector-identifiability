import pathlib, json
hv = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json").read_text(encoding="utf-8"))
print("regions keys:", list(hv["regions"]["jpsi"].keys()))
for r in ("jpsi","psi2s","ups1s"):
    v = hv["regions"][r]
    print(f"  {r}: chi2_ndf={v.get('chi2_ndf')} median={v.get('median_ratio'):.3f} pass={v.get('n_pass')}/{v.get('n_bins')}")
