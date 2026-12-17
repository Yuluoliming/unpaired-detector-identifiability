
import importlib.util, sys, time, statistics, numpy as np
spec = importlib.util.spec_from_file_location("bench_s6", "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/bench_s6_baselines.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
print("environment:", {k: m.environment()[k] for k in ["onnxruntime","torch","cpu_count"]})
# path A: direct measure, no preamble
rng = np.random.default_rng(20261106)
feed = m.make_inputs(1_000_000, rng)
r = m.measure_ort_cpu(m.REPO_ROOT/"artifacts/b0_gauss_io_v2.onnx", feed)
print("A direct:", round(r["mu_per_s"],0), r["runs_s"])
# path B: after git + python procs + gpu info
print("git:", m._git_state())
print("py procs:", len(m._python_processes()))
print("gpu:", m._gpu_info())
r2 = m.measure_ort_cpu(m.REPO_ROOT/"artifacts/b0_gauss_io_v2.onnx", feed)
print("B after subprocesses:", round(r2["mu_per_s"],0), r2["runs_s"])
