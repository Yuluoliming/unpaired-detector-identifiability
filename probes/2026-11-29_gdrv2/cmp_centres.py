
import json, numpy as np
A = json.load(open("studies/GDRV2/centres.json", encoding="utf-8"))
R = json.load(open("studies/G3-r/S4_runs.json", encoding="utf-8"))
a = A["runs"]; r = R["runs"]
print("runs:", len(a), len(r))
bad = {"theta": 0, "active": 0, "seed": 0, "m_over_err": 0, "centre_fits": 0, "missing": 0}
worst_m = 0.0; worst_name = ""
worst_theta = 0.0
err = {k: np.asarray(v.get("err", np.zeros(12))) for k, v in []}
# need the error scale: use the record's cfg err
cfg = {}
import glob
for p in glob.glob("studies/G3-r/parts/config_*.npz"):
    with np.load(p, allow_pickle=True) as z:
        name = p.split("config_")[1].split(".npz")[0]
        cfg[name] = np.asarray(z["err"], float)
for name, m in a.items():
    q = r.get(name)
    if not isinstance(q, dict):
        bad["missing"] += 1; continue
    if int(bool(m.get("active"))) != int(bool(q.get("active"))): bad["active"] += 1
    if int(m.get("seed", -1)) != int(q.get("seed", -2)): bad["seed"] += 1
    ta = np.asarray(m["theta"], float); tb = np.asarray(q["theta"], float)
    dt = float(np.abs(ta - tb).max())
    worst_theta = max(worst_theta, dt)
    if dt > 1e-12: bad["theta"] += 1
    ma = np.asarray(m["m"], float); mb = np.asarray(q["m"], float)
    e = cfg.get(q.get("cfg", "K"), np.ones(12))
    dm = float((np.abs(ma - mb) / np.maximum(e, 1e-300)).max())
    if dm > worst_m: worst_m, worst_name = dm, name
    if dm > 1e-2: bad["m_over_err"] += 1
    if "centre_fits" in q and "centre_fits" in m and int(m["centre_fits"]) != int(q["centre_fits"]):
        bad["centre_fits"] += 1
print("worst |dtheta|:", worst_theta)
print("worst |dm|/err:", "%.3e" % worst_m, "at", worst_name)
print("counts out of tolerance:", bad)
