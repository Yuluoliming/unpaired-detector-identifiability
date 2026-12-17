import json, pathlib
fit = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v6_ftail06.json").read_text(encoding="utf-8"))
hv  = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/hist_validation.json").read_text(encoding="utf-8"))
trained = {(b["region"], b["ieta"], b["ipt"]) for b in fit["per_bin"]}
print("trained bins:", len(trained))
print()
tot_in = tot_in_pass = 0
tot_out = tot_out_pass = 0
for reg in ("jpsi", "psi2s", "ups1s"):
    rows = hv["regions"][reg]["rows"]
    ins = [r for r in rows if (reg, r["ieta"], r["ipt"]) in trained]
    outs = [r for r in rows if (reg, r["ieta"], r["ipt"]) not in trained]
    pin = sum(1 for r in ins if r["dev"] <= hv["tolerance"])
    pout = sum(1 for r in outs if r["dev"] <= hv["tolerance"])
    tot_in += len(ins); tot_in_pass += pin
    tot_out += len(outs); tot_out_pass += pout
    print(f"  {reg:6s} total {len(rows):2d} | IN-SAMPLE {len(ins):2d} (pass {pin:2d}) "
          f"| OUT-OF-SAMPLE {len(outs):2d} (pass {pout:2d})")
print()
print(f"  OVERALL in-sample     : {tot_in_pass}/{tot_in}")
print(f"  OVERALL out-of-sample : {tot_out_pass}/{tot_out}  = {tot_out_pass/tot_out*100:.0f}%")
print(f"  headline 29/36 mixes both")
json.dump({"in_sample": {"n": tot_in, "pass": tot_in_pass},
           "out_of_sample": {"n": tot_out, "pass": tot_out_pass}},
          open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_in_out_of_sample.json","w"), indent=1)
print("\nwrote results/ml/closure_in_out_of_sample.json")
