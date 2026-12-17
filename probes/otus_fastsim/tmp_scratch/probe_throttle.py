
import ctypes, ctypes.wintypes as wt, time, statistics, numpy as np
class S(ctypes.Structure):
    _fields_=[("Version",wt.ULONG),("ControlMask",wt.ULONG),("StateMask",wt.ULONG)]
k=ctypes.windll.kernel32
h=k.GetCurrentProcess()
st=S(1,3,0)
ok=k.SetProcessInformation(h, 4, ctypes.byref(st), ctypes.sizeof(st))
print("SetProcessInformation rc", ok, "err", ctypes.get_last_error())
# query current
q=S(1,0,0)
ok2=k.GetProcessInformation(h, 4, ctypes.byref(q), ctypes.sizeof(q))
print("GetProcessInformation rc", ok2, "state", q.Version, q.ControlMask, q.StateMask)

import importlib.util
spec = importlib.util.spec_from_file_location("bench_s6", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/bench_s6_baselines.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng=np.random.default_rng(20261106); feed=m.make_inputs(1_000_000,rng)
path=m.REPO_ROOT/"artifacts/b0_gauss_io_v2.onnx"
print("no sleep:"); r=m.measure_ort_cpu(path,feed); print("  ",round(r["mu_per_s"],0), r["runs_s"])
time.sleep(12)
print("after 12 s sleep (throttle disabled):"); r=m.measure_ort_cpu(path,feed); print("  ",round(r["mu_per_s"],0), r["runs_s"])
