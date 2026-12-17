
import importlib.util, time, numpy as np, statistics
spec = importlib.util.spec_from_file_location("bench_s6", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/bench_s6_baselines.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng=np.random.default_rng(20261106); feed=m.make_inputs(1_000_000,rng)
path=m.REPO_ROOT/"artifacts/b0_gauss_io_v2.onnx"
import onnxruntime as ort
opts=ort.SessionOptions(); opts.intra_op_num_threads=0; opts.inter_op_num_threads=0
s=ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
names=[i.name for i in s.get_inputs()]; out=[o.name for o in s.get_outputs()]; f={k:feed[k] for k in names}
def block(n=5):
    runs=[]
    for _ in range(n):
        t=time.perf_counter(); s.run(out,f); runs.append(time.perf_counter()-t)
    return round(statistics.median(runs),4), round(1e6/statistics.median(runs),0)
def busy(seconds):
    t0=time.time()
    while time.time()-t0<seconds:
        s.run(out,f)
print("t0", block())
time.sleep(12)
print("after sleep 12s", block())
busy(20)
print("after 20 s busy", block())
busy(20)
print("after another 20 s busy", block())
