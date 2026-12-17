import json
from pathlib import Path

def load(p):
    p = Path(p)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception as e:
        return {"__error__": str(e)}

def show(title, obj, keys=None):
    print(f"\n### {title}")
    if obj is None:
        print("   (artifact missing)")
        return
    if keys:
        for k in keys:
            if isinstance(obj, dict) and k in obj:
                print(f"   {k} = {obj[k]}")
    else:
        print("   " + json.dumps(obj)[:600])

base = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint")

# --- kneeKernel readout ---
d = load(base / "Run_H_kneeKernel/d3b_readout/d3b_readout.json")
if isinstance(d, dict):
    print("### kneeKernel zero/native decomposition (d3b_readout.json)")
    entries = d.get("checkpoints") or d.get("probes") or {}
    if isinstance(entries, dict):
        for name, e in entries.items():
            if not isinstance(e, dict): continue
            print(f"   {name}: {json.dumps({k: v for k, v in e.items() if isinstance(v, (int, float, str))})[:220]}")

# --- scorecard ---
for run in ("Run_H_kneeKernel", "Run_H_D3b"):
    sc = load(base / f"scorecard/{run}/scorecard.json")
    print(f"\n### scorecard {run}")
    if isinstance(sc, dict):
        print("   selection:", sc.get("status"), "->", sc.get("selected"))
        arms = sc.get("arms") or sc.get("checkpoints") or {}
        if isinstance(arms, dict):
            for name, e in list(arms.items())[:9]:
                if not isinstance(e, dict): continue
                ax = e.get("axes") or {}
                R = (ax.get("R") or {}); C = (ax.get("C") or {})
                print(f"   {name[:46]:46s} R={R.get('gate')} within/req={R.get('within_over_required')} "
                      f"C={C.get('gate')} med={C.get('native_median')}")

# --- Upsilon medians ---
for run in ("Run_H_kneeKernel",):
    up = load(base / f"{run}/upsilon_peak_medians_native/upsilon_peak_medians.json")
    print(f"\n### Upsilon medians {run}")
    if isinstance(up, dict):
        ck = up.get("checkpoints") or up.get("results") or {}
        if isinstance(ck, dict):
            for name, e in ck.items():
                if isinstance(e, dict):
                    print(f"   {name}: {json.dumps(e)[:200]}")

# --- joint evaluation of kneeKernel ---
je = load(base / "Run_H_kneeKernel/joint_evaluation.json")
print("\n### kneeKernel joint_evaluation.json (top-level keys)")
if isinstance(je, dict):
    print("   keys:", sorted(je.keys())[:14])
