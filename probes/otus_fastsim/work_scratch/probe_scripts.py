
import os, glob, re
base = r"D:/otus_program_data/otus_fastsim/priors/biased_v1"
for f in ["t4c_k4_run_one.sh","t4c_k4_launch.sh","t4c_k4_chain.sh"]:
    for root in [r"work", base]:
        p = os.path.join(root,f)
        if os.path.exists(p):
            print("=== ", p)
            print(open(p, encoding="utf-8", errors="replace").read())
