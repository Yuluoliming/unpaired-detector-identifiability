import json, pathlib
import numpy as np

summ = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json").read_text(encoding="utf-8"))
N_TRUTH = 200_000   # --n-pairs used in the delivered training

print("Current statistical budget, per region\n")
print(f"{'region':7s} {'usable':>7s} {'truth/bin':>10s} {'eps_truth':>10s} "
      f"{'eps_anchor':>11s} {'ratio':>7s} {'N for eps_a/3':>14s}")
rows = {}
for reg, d in summ["regions"].items():
    sl = [s for s in d["slices"] if s.get("usable") and s.get("fit")]
    if not sl:
        continue
    n_bin = N_TRUTH / len(sl)
    eps_t = 1.0/np.sqrt(2*n_bin)
    eps_a = float(np.median([s["fit"]["sigma_err"]/s["fit"]["sigma"] for s in sl]))
    need = 1.0/(2*(eps_a/3)**2) * len(sl)      # total draws so that eps_truth = eps_anchor/3
    rows[reg] = {"usable": len(sl), "truth_per_bin": n_bin, "eps_truth": eps_t,
                 "eps_anchor": eps_a, "ratio": eps_t/eps_a, "n_needed_total": need}
    print(f"{reg:7s} {len(sl):7d} {n_bin:10,.0f} {eps_t*100:9.2f}% {eps_a*100:10.2f}% "
          f"{eps_t/eps_a:7.2f} {need:14,.0f}")

print("\nReading: eps_truth = 1/sqrt(2 N_bin) is the statistical error on the SIMULATED")
print("width from the truth sample alone; eps_anchor is the same for the data anchor.")
print("The ratio says how many times the truth sample is noisier than the anchor.")

print("\n=== the three uses of the prior, and what each one needs ===")
uses = {
 "1. truth template in training (--truth-source data)":
   "the truth is a BOOTSTRAP of the data's own kinematics, so the generated prior "
   "volume is IRRELEVANT here; only the number of draws matters, and drawing is free",
 "2. truth template in training (--truth-source prior)":
   "the truth comes from MG5/Pythia, so the prior volume binds directly: "
   "Upsilon(1S) has 17,262 pairs, i.e. ~1,700 per bin",
 "3. the simulator's OUTPUT":
   "the response is a continuous density, so output statistics are unbounded and "
   "free -- the prior volume does not limit the deliverable at all"
}
for k,v in uses.items(): print(f"  {k}\n      {v}")

print("\n=== what matching the CMS volume would mean ===")
print(f"  CMS OS pairs: 74,624,201")
print(f"  to match that per region in the truth template: 74.6M draws per region")
print(f"  cost: sampling only (no generation) -> minutes; this is FREE and should be done")
print(f"  but it would NOT help the Upsilon anchor, whose 3.70% error is DATASET-limited")
json.dump(rows, open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/prior_statistics_budget.json","w"), indent=1)
print("\nwrote results/ml/prior_statistics_budget.json")
