
import importlib.util, time, numpy as np
spec = importlib.util.spec_from_file_location("bench_s6", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/bench_s6_baselines.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng = np.random.default_rng(20261106)
feed = m.make_inputs(1_000_000, rng)
path = m.REPO_ROOT/"artifacts/b0_gauss_io_v2.onnx"
print("immediately:"); r=m.measure_ort_cpu(path, feed); print("  ", round(r["mu_per_s"],0), r["runs_s"])
time.sleep(10)
print("after 10 s idle, warmup 3:"); r=m.measure_ort_cpu(path, feed); print("  ", round(r["mu_per_s"],0), r["runs_s"])
time.sleep(10)
print("after 10 s idle, warmup 20:"); r=m._timings(lambda: None, 0, 0) if False else None
import onnxruntime as ort, statistics
opts=ort.SessionOptions(); opts.intra_op_num_threads=0; opts.inter_op_num_threads=0
s=ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
names=[i.name for i in s.get_inputs()]; out=[o.name for o in s.get_outputs()]; f={k:feed[k] for k in names}
for _ in range(20): s.run(out,f)
runs=[]
for _ in range(5):
    t=time.perf_counter(); s.run(out,f); runs.append(time.perf_counter()-t)
print("   warmup20 median", round(statistics.median(runs),4), "mu/s", round(1e6/statistics.median(runs),0), [round(x,4) for x in runs])
