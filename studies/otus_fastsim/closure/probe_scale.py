import json, sys
sys.stdout.reconfigure(encoding="utf-8")
new=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json",encoding="utf-8"))
print(json.dumps(new["cells"]["ups1s"]["e0_p2"]["nominal"]["params"], indent=1))
print(json.dumps(new["cells"]["ups1s"]["e0_p2"]["nominal"]["chi2_ndf"]))
print(json.dumps(new["cells"]["e0_p3"]["nominal"]["params"], indent=1))
