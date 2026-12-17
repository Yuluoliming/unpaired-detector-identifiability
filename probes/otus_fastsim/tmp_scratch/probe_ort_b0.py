
import sys, time, statistics, numpy as np
sys.path.insert(0, "C:/Users/AhrixMarin/Desktop/otus_program/src")
import onnxruntime as ort
n=1_000_000
rng=np.random.default_rng(20261106)
feed={"q":np.where(rng.random(n)<0.5,-1,1).astype(np.int8),
      "pt":np.exp(rng.uniform(np.log(3.5),np.log(200.0),n)).astype(np.float32),
      "eta":rng.uniform(-2.4,2.4,n).astype(np.float32),
      "phi":rng.uniform(-np.pi,np.pi,n).astype(np.float32),
      "z":rng.standard_normal((n,3)).astype(np.float32)}
opts=ort.SessionOptions(); opts.intra_op_num_threads=0; opts.inter_op_num_threads=0
s=ort.InferenceSession("D:/otus_program_data/otus_fastsim/artifacts/b0_gauss_io_v2.onnx", sess_options=opts, providers=["CPUExecutionProvider"])
names=[i.name for i in s.get_inputs()]; out=[o.name for o in s.get_outputs()]
f={k:feed[k] for k in names}
for _ in range(3): s.run(out,f)
runs=[]
for _ in range(5):
    t=time.perf_counter(); s.run(out,f); runs.append(time.perf_counter()-t)
print("runs", [round(r,4) for r in runs], "median", round(statistics.median(runs),4), "mu/s", round(n/statistics.median(runs),0))
