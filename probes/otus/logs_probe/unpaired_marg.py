import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/unpaired/_convergence_probe/results.json"))
print("marginal_fit:", json.dumps(d.get("marginal_fit"), indent=1)[:1200])
print("\npaired_test_decoder_read:", json.dumps(d.get("paired_test_decoder_read"), indent=1)[:800])
print("\nnotes:", json.dumps(d.get("notes"), indent=1)[:600])
