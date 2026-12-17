import json
d = json.load(open(r"D:\otus_program_data\otus_fastsim\artifacts\b0_gauss_params_v1.json", encoding="utf-8"))
print("computation:", json.dumps(d.get("computation"), indent=1))
print("notes:", d.get("notes"))
e = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T6\H3_export_result.json", encoding="utf-8"))
print("export keys:", list(e))
print("export parity:", e["parity"], "size:", e["onnx_size_bytes"], "sha:", e["onnx_sha256"])
print("export elapsed:", e.get("export_elapsed_s"))
