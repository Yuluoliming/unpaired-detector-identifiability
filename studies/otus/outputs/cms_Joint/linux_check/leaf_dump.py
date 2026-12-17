import json
from pathlib import Path

TOKENS = ("zero", "native", "ratio", "median", "max", "within", "required", "residual",
          "coverage", "pull", "std", "robust", "kernel_only", "quadrature", "mean_shift",
          "identity", "floor", "oracle")

def walk(node, path, out):
    if isinstance(node, dict):
        for k, v in node.items():
            walk(v, f"{path}.{k}" if path else str(k), out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            walk(v, f"{path}[{i}]", out)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        leaf = path.split(".")[-1].split("[")[0]
        if any(t == leaf or t in leaf for t in TOKENS):
            out.append((path, float(node)))

def dump(title, rel, keep=None, limit=40):
    p = Path(rel)
    print(f"\n{'='*74}\n{title}\n  {rel}")
    if not p.exists():
        print("  (missing)"); return
    data = json.loads(p.read_text(encoding="utf-8"))
    out = []
    walk(data, "", out)
    shown = 0
    for path, value in out:
        if keep and not all(k in path for k in keep):
            continue
        print(f"  {path} = {value:.6g}")
        shown += 1
        if shown >= limit:
            print("  ...")
            break
    if shown == 0:
        print("  (no matching numeric leaves)")

dump("kneeKernel readout", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Run_H_kneeKernel/d3b_readout/d3b_readout.json")
dump("kneeKernel scorecard", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/Run_H_kneeKernel/scorecard.json",
     keep=("decode_ratio",), limit=20)
dump("D3b scorecard", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard/Run_H_D3b/scorecard.json",
     keep=("decode_ratio",), limit=20)
