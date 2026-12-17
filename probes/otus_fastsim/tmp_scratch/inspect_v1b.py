
import json
from pathlib import Path
p = Path("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/golden_values.json")
d = json.loads(p.read_text(encoding="utf-8"))
for name, samp in d["r_k"]["samples"].items():
    print("==", name, "keys:", list(samp.keys()))
    print("  sample:", samp["sample"], "n_used:", samp["n_used"], "dropped:", samp.get("n_nonfinite_dropped"))
    print("  all keys:", list(samp["all"].keys()))
    print("  all:", {k: samp["all"][k] for k in list(samp["all"])[:12]})
    print("  n cells:", len(samp["cells"]))
    print("  cell0:", samp["cells"][0])
    print("  outside:", list(samp["outside_grid"].keys()), {k: samp["outside_grid"][k] for k in list(samp["outside_grid"])[:8]})
print("note:", d.get("note"))
print("split_column:", d.get("split_column"))
m = json.loads(Path("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json").read_text(encoding="utf-8"))
print("manifest keys:", list(m.keys()))
print(json.dumps({k: m[k] for k in m if k != "shards"}, indent=1)[:2500])
print("shard0:", json.dumps(m["shards"][0])[:600])
