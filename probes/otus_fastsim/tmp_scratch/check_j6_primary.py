import json, hashlib, os
P = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi.json"
d = json.load(open(P, encoding="utf-8"))
pr = d["proposed_proxy_cut"]["primary"]
print("primary keys:", list(pr.keys()))
print("threshold_justification:", pr.get("threshold_justification"))
print("empirical_tail_by_dR_bin_12354_B:", pr.get("empirical_tail_by_dR_bin_12354_B"))
print("expression:", pr["expression"], "| exact:", pr["exact_definition"])
print("applies_to:", json.dumps(pr["applies_to"], ensure_ascii=False))
print("scope:", pr["scope"])
mp = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J6_ttbar_dphi_measurements.json"
h = hashlib.sha256(open(mp, "rb").read()).hexdigest()
print("measurements file bytes:", os.path.getsize(mp), "sha256:", h[:16])
print("recorded:", d["inputs"]["measurements"]["sha256_after_sanitize"][:16])
print("J6 file bytes:", os.path.getsize(P))
print("gen_at:", d["generated_at_utc"], "elapsed:", d["elapsed_s"])
