import json
from pathlib import Path
h = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeKernel/history.json").read_text(encoding="utf-8"))
print(f"{'ep':>4s} {'stage_ep':>8s} {'sec':>7s} {'peakGiB':>8s} {'slices':>7s} {'val?':>5s}")
train_only, with_val = [], []
for r in h:
    se = int(r.get("stage_epoch", 0))
    val = (se % 5 == 0)
    sec = float(r.get("seconds", 0) or 0)
    (with_val if val else train_only).append(sec)
    if se <= 10 or se >= 76:
        print(f"{r.get('global_epoch'):>4} {se:>8} {sec:>7.1f} {float(r.get('peak_cuda_reserved_gb') or 0):>8.2f} {int(r.get('num_slices') or 0):>7} {str(val):>5}")
import statistics as st
def s(name, xs):
    if not xs: return
    print(f"{name}: n={len(xs)} mean={st.mean(xs):.1f}s median={st.median(xs):.1f}s min={min(xs):.1f} max={max(xs):.1f}")
s("training-only epochs ", train_only)
s("validation epochs    ", with_val)
tot = sum(train_only) + sum(with_val)
print(f"\ntotal {tot/3600:.2f} h over {len(h)} epochs; validation accounts for "
      f"{sum(with_val)/tot*100:.1f}% of wall time in {len(with_val)/len(h)*100:.0f}% of epochs")
