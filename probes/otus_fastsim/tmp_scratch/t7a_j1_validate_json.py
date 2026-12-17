import json, pathlib, math
p = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J1_onnx_feasibility.json")
raw = p.read_text(encoding="utf-8")
print("bytes", p.stat().st_size, "NaN_token", "NaN" in raw, "Inf_token", "Infinity" in raw)
d = json.loads(raw)
print("top_keys", sorted(d.keys()))
print("trained", d["trained"], "| structures", sorted(d["structures"].keys()))
print("block_count", sum(len(v) for v in d["structures"].values()))
for name, by_exp in d["structures"].items():
    for exp, b in by_exp.items():
        sp = b.get("speed") or {}
        ok = [k for k in ("onnxruntime_cpu","torch_cpu","onnxruntime_cuda","torch_cuda") if isinstance((sp.get(k) or {}).get("mu_per_s"), (int,float))]
        print(f"{name:14s} {exp:7s} {b['status']:8s} err={b.get('error_type')} ok_speed={ok}")
        if b["status"] == "success":
            op = b["onnx"]
            f = pathlib.Path(d["workspace"]) / b["onnx_path"]
            print("   onnx", b["onnx_path"], "exists", f.exists(), "size", f.stat().st_size, "json_size", op.get("size_bytes"), "opset", op.get("opset_import"), "ir", op.get("ir_version"), "nodes", op.get("node_count"))
            print("   parity_max", (b.get("parity") or {}).get("max_abs_diff"))
print("cuda_usage", d["onnxruntime_cuda_usage"]["cuda_graphs_ok"], d["onnxruntime_cuda_usage"]["cuda_graphs_failed"])
print("notes", len(d["notes"]), "findings", len(d["findings"]))
print("dynamo_repro_status", d["dynamo_env_bug_repro"]["status"], d["dynamo_env_bug_repro"]["error_type"])
