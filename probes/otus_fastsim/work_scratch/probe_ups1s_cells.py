import numpy as np
ETA = np.array([0, 0.6, 1.2, 1.8, 2.4]); PT = np.array([3.5, 5, 8, 15, 40, 200])
d = np.load(r"D:/otus_program_data/otus_fastsim/priors/fsr_v1/ups1s_fsr_v1.npz")
e1, e2, p1, p2, m = d["eta1"], d["eta2"], d["pt1"], d["pt2"], d["m"]
acc = (np.abs(e1) < 2.4) & (np.abs(e2) < 2.4) & (p1 > 3.5) & (p2 > 3.5) & (m >= 9.10) & (m < 9.86)
abseta = 0.5 * (np.abs(e1) + np.abs(e2)); apt = 0.5 * (p1 + p2)
ieta = np.clip(np.searchsorted(ETA, abseta, side="right") - 1, 0, 3)
ipt = np.clip(np.searchsorted(PT, apt, side="right") - 1, 0, 4)
cnt = np.zeros((4, 5), int)
for a, b in zip(ieta[acc], ipt[acc]):
    cnt[a, b] += 1
print("total in window+acc", int(acc.sum()))
print(cnt)
print("train12 >=500:", int((cnt[:, 1:4] >= 500).sum()), "/12; max train cell", int(cnt[:, 1:4].max()),
      "ipt4 max", int(cnt[:, 4].max()))
