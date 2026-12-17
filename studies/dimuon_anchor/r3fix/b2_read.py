
import json
a=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json"))
print(json.dumps(a.get("fd_noise"),ensure_ascii=False)[:900])
r=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_reconcile.json"))
print(list(r.keys()))
print(json.dumps(r.get("npz_failure_mechanism"),ensure_ascii=False)[:1800])
