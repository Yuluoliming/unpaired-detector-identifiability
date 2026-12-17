import pathlib, re
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fit_anchors_v2.py")
s = p.read_text(encoding="utf-8")
s = s.replace(
"from ml.neural_response import NeuralResponse, dimuon_mass, reco_fourvec, soft_core_sigma  # noqa: E402",
"from ml.fastsim import pair_observables  # noqa: E402\nfrom ml.neural_response import NeuralResponse, dimuon_mass, reco_fourvec, soft_core_sigma  # noqa: E402")
# delete the local duplicate pair_obs definition
s = re.sub(
r"def pair_obs\(pt1, eta1, phi1, pt2, eta2, phi2, mass=0\.1056583755\):.*?\n\n\n",
"", s, flags=re.S)
s = s.replace("pair_obs(", "pair_observables(")
s = s.replace("pair_observables(mm[0]... ", "pair_observables(mm[0]... ")
p.write_text(s, encoding="utf-8")
print("def pair_obs remaining:", s.count("def pair_obs"))
print("pair_observables calls:", s.count("pair_observables("))
