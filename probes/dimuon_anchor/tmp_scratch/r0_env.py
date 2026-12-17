import importlib.metadata as md, platform, sys, os, subprocess, torch
os.makedirs("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/release", exist_ok=True)
pkgs = ["numpy","scipy","torch","uproot","awkward","matplotlib","PyYAML","PyMuPDF","pandas","onnx","onnxruntime","pytest","nbformat","nbconvert","jupyter-client","notebook","h5py","numba","boost-histogram","particle","hepstats","vector","zstandard"]
lines = []
lines.append("environment snapshot for dimuon_anchor release preparation")
lines.append("generated_utc=2026-11-06")
lines.append("python=" + sys.version.replace("\n"," "))
lines.append("python_executable=" + sys.executable)
lines.append("platform=" + platform.platform())
lines.append("machine=" + platform.machine())
lines.append("processor=" + platform.processor())
lines.append("cpu_count=" + str(os.cpu_count()))
lines.append("")
lines.append("[packages]")
for name in pkgs:
    try:
        lines.append(f"{name}=={md.version(name)}")
    except Exception:
        lines.append(f"{name}=NOT_INSTALLED")
lines.append("")
lines.append("[torch]")
lines.append("torch_version=" + torch.__version__)
lines.append("cuda_available=" + str(torch.cuda.is_available()))
if torch.cuda.is_available():
    lines.append("cuda_version=" + str(torch.version.cuda))
    for i in range(torch.cuda.device_count()):
        lines.append(f"gpu_{i}=" + torch.cuda.get_device_name(i))
lines.append("")
lines.append("[pip freeze]")
out = subprocess.run([sys.executable,"-m","pip","freeze"], capture_output=True, text=True, timeout=180)
lines.append(out.stdout.strip())
open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/release/env_snapshot.txt","w",encoding="utf-8").write("\n".join(lines)+"\n")
print("\n".join(lines[:40]))
print("WROTE docs/release/env_snapshot.txt lines", len(lines))
