import numpy as np, glob
z = np.load(r"C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/tmp_fixture_trials/fixture_trial/part-0000.npz")
m = z["m"]
print("rows", m.size)
for lo, hi in ((0,2.4),(2.4,2.55),(2.55,3.55),(3.55,4.1),(8.9,9.0),(9.0,9.92),(9.92,20),(20,1e9)):
    print(f"[{lo},{hi}) -> {int(np.count_nonzero((m>=lo)&(m<hi)))}")
low = m < 2.4
print("low-mass pt1 range", z["pt1"][low].min() if low.any() else None, z["pt1"][low].max() if low.any() else None)
print("low-mass m sample", m[low][:5])
print("first 5 rows m", m[:5], "pt1", z["pt1"][:5], "eta1", z["eta1"][:5])
print("event_id first", z["event_id"][:5], "last", z["event_id"][-5:])
