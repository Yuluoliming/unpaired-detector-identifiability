
import json, pathlib
p = pathlib.Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T6\H4_b0_val_metrics.json")
j = json.loads(p.read_text(encoding="utf-8"))
def walk(o, pre="", depth=0):
    if depth > 2: return
    if isinstance(o, dict):
        for k, v in o.items():
            if isinstance(v, (dict, list)):
                print(pre + k, type(v).__name__, (len(v) if hasattr(v, "__len__") else ""))
                walk(v, pre + "  ", depth + 1)
            else:
                s = str(v)
                print(pre + k, "=", s[:120])
    elif isinstance(o, list) and o:
        walk(o[0], pre + "[0].", depth + 1)
walk(j)
