
import json, statistics
o=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json",encoding="utf-8"))
print("status", o["status"], "git", o["git"], "schema", o["schema"])
ic=o["idle_check"]
print("idle mean", ic["mean_busy_pct"], "max", ic["max_busy_pct"], "samples", ic["samples_busy_pct"], "passed", ic["passed"])
print("other python:", ic["other_python_processes"])
lt=o["load_trace"]; b=[x["busy_pct"] for x in lt]
print("load_trace n", len(b), "mean", round(statistics.mean(b),2), "max", max(b), "p95", round(sorted(b)[int(0.95*len(b))],2))
for name,m in o["models"].items():
    print(name, "onnx", m["onnx"]["size_bytes"], m["onnx"]["sha256"][:12])
    print("   cpu", round(m["ort_cpu"]["mu_per_s"],0), "median_s", round(m["ort_cpu"]["median_s"],5))
    print("   ort_cuda", m["ort_cuda"].get("status"), (m["ort_cuda"].get("error") or "")[:120])
    print("   torch_cuda", round(m["torch_cuda"]["mu_per_s"],0), "median_s", round(m["torch_cuda"]["median_s"],6))
    print("   agreement", m["output_agreement"])
    print("   c6", m["c6"])
print("verdict", o["c6_verdict"])
