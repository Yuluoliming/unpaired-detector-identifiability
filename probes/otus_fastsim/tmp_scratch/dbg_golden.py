
import sys
sys.path.insert(0, "C:/Users/AhrixMarin/Desktop/otus_program/src")
from otus_fastsim.models.stub_gauss import load_golden_payload
payload, source = load_golden_payload(None)
print("path", source.path, type(source.path))
print("dataset", source.dataset)
print("keys", list(payload.keys()))
print("r_k keys", list(payload.get("r_k", {}).keys()))
print("cells", len(payload["r_k"]["train_cells"]))
