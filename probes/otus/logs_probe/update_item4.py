from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old = """4. **The trainable-amplitude arms fail downward.** `Run_H_kneeAmpTrain` (827,452
   parameters, live decoder) delivers 0.782x CMS at Upsilon and its learned factor is
   bimodal with 57.8 % of events on the lower clamp (memory §1.48-§1.49). The marginal
   objective has no term that ties the decoded width to the requirement."""
new = """4. **The trainable-amplitude arms fail downward.** `Run_H_kneeAmpTrain` (827,452
   parameters, live decoder) delivered 0.782x CMS at Upsilon in the single published seed,
   with a bimodal learned factor (57.8 % of events on the lower clamp; memory
   §1.48-§1.49). The five-seed replication run in this session gives **0.699-0.847 (mean
   0.777, std 0.058)** with the amplitude collapse in all five seeds (§8): the direction is
   robust, the point value is not. The marginal objective has no term that ties the decoded
   width to the requirement."""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("0-item-4 updated")
