
import json
d=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_by_cell_set.json"))
print(d["suggested_sentence"]); print(); print(d["suggested_sentence_short"]); print()
for row in d["table_3x2"]: print(row)
print("validation", d["artifact_validation"]["max_abs_delta"])
print("sets", {k:v["n"] for k,v in d["sets"].items()})
