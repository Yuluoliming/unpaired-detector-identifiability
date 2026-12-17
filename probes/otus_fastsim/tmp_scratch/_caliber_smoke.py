import sys, numpy as np
sys.path.insert(0, r"C:/Users/AhrixMarin/Desktop/otus_program/src")
from otus_fastsim import caliber
print(caliber.caliber_ids(), caliber.DEFAULT_CALIBER, caliber.DR_MAX_PRIME)
print(caliber.normalise("B'"), caliber.normalise("b_prime"), caliber.normalise("Aprime"))
dR = np.array([0.001, 0.0099999998, 0.01, 0.02, np.nan], dtype=np.float32)
pd = np.array([1,1,1,0,1], dtype=np.uint8)
for c in ("A","B","Aprime","Bprime"):
    print(c, caliber.mask(c, dR=dR, pass_dxy=pd).tolist())
print(caliber.n_removed_by_prime(dR=dR, pass_dxy=pd, base_caliber="B"))
print(caliber.describe("Bprime"))
try:
    caliber.mask("Bprime", pass_dxy=pd)
except ValueError as e:
    print("ERR", e)

