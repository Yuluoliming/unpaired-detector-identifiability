
import importlib.util, time, statistics, numpy as np
spec = importlib.util.spec_from_file_location("bench_s6", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/bench_s6_baselines.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng=np.random.default_rng(20261106); feed=m.make_inputs(1_000_000,rng)
path=m.REPO_ROOT/"artifacts/b0_gauss_io_v2.onnx"
import onnxruntime as ort
opts=ort.SessionOptions(); opts.intra_op_num_threads=0; opts.inter_op_num_threads=0
s=ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
names=[i.name for i in s.get_inputs()]; out=[o.name for o in s.get_outputs()]; f={k2:feed[k2] for k2 in names}
def timed(n=5):
    rows=[]
    for _ in range(n):
        c0=time.process_time(); t=time.perf_counter(); s.run(out,f); w=time.perf_counter()-t; c1=time.process_time()
        rows.append((round(w,4), round((c1-c0)/w,2)))
    return rows
for _ in range(3): s.run(out,f)
print("fast:", timed())
time.sleep(12)
print("after sleep:", timed())
