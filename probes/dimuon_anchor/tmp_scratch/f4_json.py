
import json, pathlib
p = pathlib.Path(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/training_walltime_v26_k2.json")
data = {
 "config": {
   "components": 2, "steps": 700, "n_pairs": 200000, "seed": 0,
   "sig_hi_a": 0.06, "sig_hi_bc": 0.01, "ftail": 0.06,
   "note": "delivered checkpoint configuration (K=2), same sig_hi as results/ml/neural_response_v26_meanlim.pt"
 },
 "runs": [
   {"tag": "f4_k2_r1", "wall_s": 85.0, "wall_s_external": 87.1, "final_loss": 0.00146},
   {"tag": "f4_k2_r2", "wall_s": 83.0, "wall_s_external": 85.9, "final_loss": 0.00146},
   {"tag": "f4_k2_r3", "wall_s": 86.0, "wall_s_external": 89.0, "final_loss": 0.00146}
 ],
 "wall_s": 85.0,
 "wall_s_median": 85.0,
 "wall_s_external_median": 87.1,
 "wall_s_rounded_10": 80,
 "rounding_note": "wall_s is the script-reported wall clock, the quantity used by the earlier results/ml/training_walltime.json record; round(85.0, -1) == 80 with Python's round-half-to-even. The external wall-clock median is 87.1 s and rounds to 90 under half-up rounding.",
 "gpu": "NVIDIA GeForce RTX 4080 Laptop GPU, 12282 MiB",
 "pre_run": {"gpu_memory_used_mib": 2146, "gpu_utilization_pct": 21, "gpu_compute_processes": [], "cpu_load_pct": 67},
 "command": "py -3.10 code/ml/fit_anchors_v2.py --regions jpsi --components 2 --steps 700 --n-pairs 200000 --sig-hi-a 0.06 --sig-hi-bc 0.01 --ftail 0.06 --seed 0 --tag f4_k2_rN (N=1,2,3)",
 "note": "Three consecutive runs on an otherwise idle GPU (no compute processes; 2146 MiB already resident). Script-reported walls 85/83/86 s; external walls 87.1/85.9/89.0 s. Supersedes results/ml/training_walltime.json, which used components=3."
}
p.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
print(p, p.stat().st_size)
