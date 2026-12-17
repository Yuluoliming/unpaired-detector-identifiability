import json
from pathlib import Path
a = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/headroom_repro_a/results.json").read_text())
b = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/headroom_repro_b/results.json").read_text())
sa = a["samples"]["jpsi"]["paired_subset"]; sb = b["samples"]["jpsi"]["paired_subset"]
print("subset seed:", sa["seed"], sb["seed"], "same:", sa["seed"]==sb["seed"])
print("indices sha:", sa["indices_sha256"][:16], sb["indices_sha256"][:16], "same:", sa["indices_sha256"]==sb["indices_sha256"])
print("per-event ratio:", a["samples"]["jpsi"]["per_event"]["ratio_to_identity_mean"],
      b["samples"]["jpsi"]["per_event"]["ratio_to_identity_mean"])
print("distribution improvement:", a["samples"]["jpsi"]["distribution_unfolding"]["headroom_recovered"],
      b["samples"]["jpsi"]["distribution_unfolding"]["headroom_recovered"])
