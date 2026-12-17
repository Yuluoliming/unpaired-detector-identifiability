
import importlib.util, time, numpy as np
spec = importlib.util.spec_from_file_location("bench_s6", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/bench_s6_baselines.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
rng=np.random.default_rng(20261106); feed=m.make_inputs(1_000_000,rng)
path=m.REPO_ROOT/"artifacts/b0_gauss_io_v2.onnx"
import onnxruntime as ort, statistics
opts=ort.SessionOptions(); opts.intra_op_num_threads=0; opts.inter_op_num_threads=0
s=ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
names=[i.name for i in s.get_inputs()]; out=[o.name for o in s.get_outputs()]; f={k:feed[k] for k in names}
def block(n=5):
    runs=[]
    for _ in range(n):
        t=time.perf_counter(); s.run(out,f); runs.append(time.perf_counter()-t)
    return [round(x,4) for x in runs]
print("warmup now", block(3))
time.sleep(12)
print("after sleep block1", block())
print("block2", block())
print("block3", block())
print("block4", block())
