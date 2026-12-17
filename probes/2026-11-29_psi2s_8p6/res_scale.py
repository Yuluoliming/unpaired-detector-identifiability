
import json, os, math
H = os.path.dirname(os.path.abspath(__file__))
a = json.load(open(os.path.join(H, "kpsi.json")))
cs = list(a["cells"].keys())
print("cell   gen_var   model_var  data_var   res_model  res_needed   s_implied   se_s")
out = {"cells": {}, "note": "implied resolution scale from the window variances; gen = generator level, model = after the kernel, data = background subtracted"}
for c in cs:
    p = a["cells"][c]
    g, m, d = p["gen_var"], p["model_var"], p["data_var"]
    rm = m - g
    rn = d - g
    s = math.sqrt(rn / rm) if rm > 0 and rn > 0 else float("nan")
    sev = p["data_se_var"]
    # d s / s = 0.5 * se_var / res_needed
    se = 0.5 * sev / rn * s if rn > 0 else float("nan")
    print("%2s  %.6f  %.6f  %.6f  %.6f  %+.6f   %.3f    %.3f" % (c, g, m, d, rm, rn, s, se))
    out["cells"][c] = {"gen_var": g, "model_var": m, "data_var": d, "res_model": rm,
                       "res_needed": rn, "s_implied": s, "se_s": se,
                       "ratio_res_needed_over_model": rn / rm if rm > 0 else None}
json.dump(out, open(os.path.join(H, "res_scale.json"), "w", encoding="utf-8"), indent=1)
print("min/max s_implied %.3f %.3f" % (min(v["s_implied"] for v in out["cells"].values()),
                                        max(v["s_implied"] for v in out["cells"].values())))
