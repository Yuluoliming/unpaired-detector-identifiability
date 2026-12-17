import numpy as np
z = np.load(r"D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1/part-0000.npz")
print("event_id min/max", int(z["event_id"].min()), int(z["event_id"].max()))
q1 = z["q1"]; q2 = z["q2"]
print("q1 + frac", float((q1 > 0).mean()), "os frac", float(((q1*q2) < 0).mean()))
print("nMuon min/max", int(z["nMuon"].min()), int(z["nMuon"].max()))
