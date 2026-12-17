import numpy as np
d = np.load(r"D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1.npz")
e1, e2, p1, p2, m = d["eta1"], d["eta2"], d["pt1"], d["pt2"], d["m"]
eta_acc = (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4)
acc = eta_acc & (p1 > 3.5) & (p2 > 3.5)
win = (m >= 9.10) & (m < 9.86)
print("n", m.size)
print("eta_acc", int(eta_acc.sum()), f"{100*eta_acc.mean():.2f}%")
print("pt>3.5 both", int(((p1 > 3.5) & (p2 > 3.5)).sum()))
print("anchor_acc", int(acc.sum()))
print("anchor_acc & window", int((acc & win).sum()))
print("m<8.5 and anchor_acc", int((acc & (m < 8.5)).sum()))
