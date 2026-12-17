
import json, os, platform, sys, time
sys.path.insert(0, r"C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_stage\src")

import numpy as np
import torch

CKPT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src\dimuon_anchor_release", "models", "response_v26.pt")
ONNX = os.path.join(r"D:\otus_program_data\dimuon_anchor\release_artifacts", "models", "response_v26.onnx")

N = 1_000_000
SEED = 20261105
rng = np.random.default_rng(SEED)
pt  = rng.uniform(4.0, 40.0, N)
eta = rng.uniform(-2.4, 2.4, N)
phi = rng.uniform(-np.pi, np.pi, N)
q   = rng.choice(np.array([-1.0, 1.0]), size=N)

# ---- process peak RSS helpers (Windows) ----
import ctypes
from ctypes import wintypes
class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_k32.GetCurrentProcess.restype = wintypes.HANDLE
_psapi = ctypes.WinDLL("psapi", use_last_error=True)
_psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
_psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
def proc_mem_mb():
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    ok = _psapi.GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    if not ok:
        return {"error": ctypes.get_last_error()}
    return {"peak_ws_mb": c.PeakWorkingSetSize / 1e6, "ws_mb": c.WorkingSetSize / 1e6}

def timed(fn, repeats=3):
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return {"repeats_s": [round(t, 3) for t in ts], "best_s": min(ts), "median_s": float(np.median(ts))}

out = {}
out["machine"] = {"platform": platform.platform(), "processor": platform.processor() or "unknown",
                  "cpu_count": os.cpu_count()}
out["software"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                   "torch": torch.__version__, "torch_cuda": torch.version.cuda,
                   "torch_num_threads": torch.get_num_threads()}
import onnxruntime as ort
out["software"]["onnxruntime"] = ort.__version__
out["software"]["onnxruntime_providers"] = ort.get_available_providers()
out["inputs"] = {"n_muons": N, "pt_range_gev": [4.0, 40.0], "eta_range": [-2.4, 2.4], "charge_pm1": True, "seed": SEED}

# ---- torch CPU ----
from dimuon_anchor.api import load_response
resp_cpu = load_response(CKPT, device="cpu")
out["model"] = {"n_components": resp_cpu.n_components, "scale_ladder": list(resp_cpu.scale_ladder),
                "has_common_mode": resp_cpu.has_common_mode, "ckpt_sha256": resp_cpu.ckpt_sha256}
t = timed(lambda: resp_cpu.sample(pt, eta, phi, q, rng=np.random.default_rng(SEED)), repeats=3)
out["torch_cpu_full_sample"] = t
out["torch_cpu_full_sample"]["muons_per_s"] = N / t["best_s"]
out["torch_cpu_mem_after"] = proc_mem_mb()
out["torch_cpu_mem_after"]["note"] = "cumulative process peak after torch CPU sampling"

# ---- torch GPU ----
resp_gpu = load_response(CKPT, device="cuda")
torch.cuda.reset_peak_memory_stats()
t = timed(lambda: resp_gpu.sample(pt, eta, phi, q, rng=np.random.default_rng(SEED)), repeats=3)
out["torch_gpu_full_sample"] = t
out["torch_gpu_full_sample"]["muons_per_s"] = N / t["best_s"]
out["torch_gpu_mem"] = {"max_memory_allocated_mb": torch.cuda.max_memory_allocated() / 1e6,
                        "max_memory_reserved_mb": torch.cuda.max_memory_reserved() / 1e6,
                        "current_allocated_mb": torch.cuda.memory_allocated() / 1e6,
                        "device_name": torch.cuda.get_device_name(0),
                        "total_memory_mb": torch.cuda.get_device_properties(0).total_memory / 1e6}

# ---- onnxruntime CPU ----
sess = ort.InferenceSession(ONNX, providers=["CPUExecutionProvider"])
inp = sess.get_inputs()[0].name
outs = [o.name for o in sess.get_outputs()]
out["onnx"] = {"input": inp, "outputs": outs, "providers": sess.get_providers()}
feat = np.stack([np.log(pt) / 5.0, eta, np.abs(eta), q], axis=1).astype(np.float32)

def ort_sample():
    r = np.random.default_rng(SEED)
    log_w, f_tail, mu, L, core_sigma, off = sess.run(None, {inp: feat})
    u = r.random(N)
    cw = np.cumsum(np.exp(log_w), axis=1)
    comp = (cw < u[:, None]).sum(axis=1).clip(0, log_w.shape[1] - 1)
    eps = r.standard_normal((N, 3))
    rows = np.arange(N)
    abc = mu[rows, comp] + np.einsum("nij,nj->ni", L[rows, comp], eps)
    pT_reco = pt * (1.0 + abc[:, 0])
    eta_reco = eta + abc[:, 1]
    phi_reco = np.arctan2(np.sin(phi + abc[:, 2]), np.cos(phi + abc[:, 2]))
    return pT_reco, eta_reco, phi_reco, core_sigma

t = timed(ort_sample, repeats=3)
out["ort_cpu_full_sample"] = t
out["ort_cpu_full_sample"]["muons_per_s"] = N / t["best_s"]
out["ort_cpu_forward_only"] = timed(lambda: sess.run(None, {inp: feat}), repeats=3)
out["ort_cpu_mem_after"] = proc_mem_mb()
out["ort_cpu_mem_after"]["note"] = "cumulative process peak after ORT CPU sampling (includes torch model loaded earlier)"

print(json.dumps(out, indent=2))
with open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\probes\dimuon_anchor\tmp_perf_bench\perf_infer.json"), "w") as f:
    json.dump(out, f, indent=2)