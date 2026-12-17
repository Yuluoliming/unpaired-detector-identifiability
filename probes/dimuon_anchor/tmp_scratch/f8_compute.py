import json
from pathlib import Path
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/matched_pt_jpsi_z.json"))
print("method:", d["method"])
print("caveat:", d["caveat"])
for r in d["rows"]:
    eta=r["eta"]
    z=r["z_weighted_sigma_MeV"]; j=r["jpsi_sigma_MeV"]
    zd=r["z_deconvolved_sigma_MeV"]
    print(eta, "jpsi %.9f" % j, "z %.9f" % z, "z/j %.6f" % (z/j),
          "jrel %.6f%%" % (100*r["jpsi_rel"]), "zrel %.6f%%" % (100*r["z_weighted_rel"]),
          "relratio %.6f" % (r["z_weighted_rel"]/r["jpsi_rel"]),
          "deconv %.9f" % zd, "deconv/j %.6f" % (zd/j),
          "deconvrel %.6f%%" % (100*zd/91187.6),
          "deconvrel/jrel %.6f" % ((zd/91187.6)/r["jpsi_rel"]))
print("ranges")
print("z/j", min(r["z_weighted_sigma_MeV"]/r["jpsi_sigma_MeV"] for r in d["rows"]), max(r["z_weighted_sigma_MeV"]/r["jpsi_sigma_MeV"] for r in d["rows"]))
print("rel", min(r["z_weighted_rel"]/r["jpsi_rel"] for r in d["rows"]), max(r["z_weighted_rel"]/r["jpsi_rel"] for r in d["rows"]))
print("deconv/j", min(r["z_deconvolved_sigma_MeV"]/r["jpsi_sigma_MeV"] for r in d["rows"]), max(r["z_deconvolved_sigma_MeV"]/r["jpsi_sigma_MeV"] for r in d["rows"]))
print("deconv rel rel", min((r["z_deconvolved_sigma_MeV"]/91187.6)/r["jpsi_rel"] for r in d["rows"]), max((r["z_deconvolved_sigma_MeV"]/91187.6)/r["jpsi_rel"] for r in d["rows"]))
# table III values
tab={"jpsi":[39.7,45.0,58.1],"z":[638.5,906.6,1164.9],"ztot":[1668.1915469331861,1891.459624405836,2186.8196124912506]}
print("table ratios freevoigt/jpsi", [tab["z"][i]/tab["jpsi"][i] for i in range(3)])
print("table ratios ztot/jpsi", [tab["ztot"][i]/tab["jpsi"][i] for i in range(3)])
print("table sigmamu", [100*tab["z"][i]/91187.6 for i in range(3)], [100*tab["ztot"][i]/91187.6 for i in range(3)])
