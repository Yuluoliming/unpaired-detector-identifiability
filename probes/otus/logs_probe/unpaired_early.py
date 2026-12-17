import json
d = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/unpaired/_convergence_probe/results.json"))
print("verdict:", json.dumps(d.get("verdict"), indent=1)[:800])
enc = d.get("encoder", {})
print("\nencoder top:", list(enc.keys())[:5])
print(json.dumps(enc, indent=1)[:1500])
print("\ndecoder_response:", json.dumps(d.get("decoder_response"), indent=1)[:1200])
print("\nmarginal_fit:", json.dumps(d.get("marginal_fit"), indent=1)[:800])
