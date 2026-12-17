
import json
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S4_b5_training.json"
obj = json.load(open(p, encoding="utf-8"))
def get(path):
    cur = obj
    for k in path.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    return cur
print("keys:", list(obj)[:20])
print("early_stop:", json.dumps(get("early_stop"), ensure_ascii=False))
print("initial_val:", json.dumps(get("initial_val"), ensure_ascii=False)[:400])
print("epochs:", [(e.get("epoch"), e.get("val_mmd"), e.get("train_loss")) for e in (get("epochs") or [])])
print("timing:", json.dumps(get("timing"), ensure_ascii=False)[:300])
print("model.n_parameters:", get("model.n_parameters"))
print("identity max_abs:", get("identity.max_abs_delta_r_over_val"), get("identity.is_b0e_identical"))
print("data:", json.dumps(get("data"), ensure_ascii=False)[:400])
