
import importlib.util, time, statistics, ctypes, ctypes.wintypes as wt, numpy as np
k=ctypes.windll.kernel32
class FT(ctypes.Structure): _fields_=[("lo",wt.DWORD),("hi",wt.DWORD)]
class PT(ctypes.Structure): _fields_=[("c",FT),("e",FT),("k",FT),("u",FT)]
def cpu_times():
    p=PT(); k.GetProcessTimes(k.GetCurrentProcess(), ctypes.byref(p.c), ctypes.byref(p.e), ctypes.byref(p.k), ctypes.byref(p.u))
    def sec(f): return (f.hi<<32|f.lo)/1e7
    return sec(p.u)+sec(p.k)
class PMC(ctypes.Structure): _fields_=[("cb",wt.DWORD),("PageFaultCount",wt.DWORD),("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t)]
def ws():
    m=PMC(); m.cb=ctypes.sizeof(m); k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(m), m.cb); return m.WorkingSetSize/2**20

spec = importlib.util.spec_from_file_location("bench_s6", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/bench_s6_baselines.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng=np.random.default_rng(20261106); feed=m.make_inputs(1_000_000,rng)
path=m.REPO_ROOT/"artifacts/b0_gauss_io_v2.onnx"
import onnxruntime as ort
opts=ort.SessionOptions(); opts.intra_op_num_threads=0; opts.inter_op_num_threads=0
s=ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
names=[i.name for i in s.get_inputs()]; out=[o.name for o in s.get_outputs()]; f={k2:feed[k2] for k2 in names}
def timed(n=5):
    wall=[]; cores=[]
    for _ in range(n):
        c0=cpu_times(); t=time.perf_counter(); s.run(out,f); w=time.perf_counter()-t; c1=cpu_times()
        wall.append(w); cores.append((c1-c0)/w)
    return round(statistics.median(wall),4), round(statistics.median(cores),2), round(ws(),0)
for _ in range(3): s.run(out,f)
print("fast:", timed())
time.sleep(12)
print("after sleep:", timed())
time.sleep(5)
print("again:", timed())
